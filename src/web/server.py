"""Zero-dependency ThreadingHTTPServer Web backend for VibeResume."""

from __future__ import annotations

import base64
import json
import mimetypes
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from src.agents import CoachAgent, ForensicsAgent, JobMatchAgent, ResumeAgent
from src.config import (
    Settings,
    get_charts_dir,
    get_data_dir,
    get_exports_dir,
    get_project_root,
    get_runs_dir,
    sanitize_filename_slug,
)
from src.engine import ClaimEvidenceLedger, DynamicOrchestrator, FixedRoundRobinOrchestrator
from src.engine.interactive_coach import (
    apply_unlocked_skills_to_forensics,
    evaluate_mock_interview_answer,
    run_study_tutor_turn,
    verify_experiment_and_unlock,
)
from src.engine.session_chat import handle_project_chat_turn
from src.harvesters import (
    build_portfolio_bundle,
    discover_local_agent_sessions,
    discover_local_workspaces,
    harvest_project_bundle,
    is_meaningful_default_workspace,
)
from src.llm_client import BaseLLMClient, OpenAICompatClient
from src.schemas import CareerConstraints, ProjectForensicsArtifact, RunRecord
from src.tools import VibeResumeToolbox
from src.validators import (
    validate_coach_output,
    validate_forensics_output,
    validate_job_match_output,
    validate_resume_output,
)


def _read_json_if_exists(path: Path) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _get_imported_registry_path() -> Path:
    cache_dir = get_runs_dir() / "local_harvest_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "imported_workspaces.json"


def _load_imported_workspaces() -> list[dict[str, Any]]:
    raw = _read_json_if_exists(_get_imported_registry_path())
    if not isinstance(raw, list):
        return []
    valid: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict) or not item.get("workspace_key"):
            continue
        logs = [p for p in (item.get("readable_log_paths") or []) if Path(p).is_file()]
        wpath = str(item.get("workspace_path") or "").strip()
        has_repo = bool(wpath and Path(wpath).is_dir())
        if not logs and not has_repo:
            continue
        item["readable_log_paths"] = logs
        item["all_log_paths"] = logs
        item["repo_exists"] = has_repo
        item["readable"] = True
        valid.append(item)
    return valid


def _save_imported_workspace(entry: dict[str, Any]) -> None:
    existing = [w for w in _load_imported_workspaces() if w.get("workspace_key") != entry.get("workspace_key")]
    updated = [entry] + existing[:19]
    _get_imported_registry_path().write_text(
        json.dumps(updated, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _merge_discovered_and_imported_workspaces(max_per_tool: int = 20) -> list[dict[str, Any]]:
    imported = _load_imported_workspaces()
    discovered = discover_local_workspaces(max_per_tool=max_per_tool)
    seen = {w["workspace_key"] for w in imported}
    merged = list(imported)
    for w in discovered:
        w["default_selected"] = is_meaningful_default_workspace(w)
        if w["workspace_key"] not in seen:
            merged.append(w)
            seen.add(w["workspace_key"])
    return merged


class VibeResumeHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying optional injected LLM client factory for offline tests."""

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        llm_factory: Any = None,
    ) -> None:
        super().__init__(server_address, handler_class)
        self.llm_factory = llm_factory
        self.latest_runs: dict[str, RunRecord] = {}


class VibeResumeRequestHandler(BaseHTTPRequestHandler):
    """REST API and static UI handler for VibeResume Workbench."""

    server: VibeResumeHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output tidy
        return

    def _make_llm(self) -> tuple[BaseLLMClient, bool]:
        if self.server.llm_factory is not None:
            return self.server.llm_factory(), False
        return OpenAICompatClient(Settings.load()), True

    def _send_json(self, status: int, data: Any) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file_whitelisted(self, base_dir: Path, rel_name: str) -> None:
        safe_base = base_dir.resolve()
        candidate = (safe_base / unquote(rel_name)).resolve()
        if not str(candidate).startswith(str(safe_base)) or not candidate.is_file():
            self._send_json(404, {"error": "文件不存在或路径越界已被拦截"})
            return
        mime, _ = mimetypes.guess_type(str(candidate))
        content = candidate.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        if candidate.suffix.lower() in (".docx", ".pdf"):
            self.send_header("Content-Disposition", f'attachment; filename="{candidate.name}"')
        self.end_headers()
        self.wfile.write(content)

    def _read_post_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 25_000_000:
            return {}
        body = self.rfile.read(length).decode("utf-8", errors="replace")
        obj = json.loads(body)
        if not isinstance(obj, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return obj

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            html_file = Path(__file__).resolve().parent / "index.html"
            raw = html_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/overview":
            settings = Settings.load()
            presets = _read_json_if_exists(get_data_dir() / "preset_scenarios.json") or {}
            projects = _read_json_if_exists(get_data_dir() / "sample_projects.json") or {}
            jobs = _read_json_if_exists(get_data_dir() / "jobs_catalog.json") or {}
            bench = _read_json_if_exists(get_runs_dir() / "benchmark_summary.json")
            ut_rep = _read_json_if_exists(get_runs_dir() / "unit_tests_report.json")
            saved_runs = sorted(p.name for p in get_runs_dir().glob("TC-*.json"))
            self._send_json(
                200,
                {
                    "active_model": settings.deepseek_model,
                    "api_key_ready": settings.has_valid_api_key(),
                    "unit_tests": presets.get("unit_tests", []),
                    "scenarios": presets.get("scenarios", []),
                    "projects": projects.get("projects", []),
                    "jobs": jobs.get("jobs", []),
                    "benchmark_summary": bench,
                    "unit_tests_report": ut_rep,
                    "saved_runs": saved_runs,
                },
            )
            return

        if path == "/api/local-sessions":
            sessions = discover_local_agent_sessions(max_per_tool=10)
            self._send_json(200, {"sessions": sessions})
            return

        if path == "/api/workspaces":
            local_ws = _merge_discovered_and_imported_workspaces(max_per_tool=20)
            projects_raw = (_read_json_if_exists(get_data_dir() / "sample_projects.json") or {}).get("projects", [])
            default_run_map = {
                "PROJ-AGENT-HUB": "TC-03_dynamic.json",
                "PROJ-RAG-VIBE": "TC-01_dynamic.json",
                "PROJ-DATA-PIPE": "TC-04_dynamic.json",
                "PROJ-TOY-SCRIPT": "TC-05_dynamic.json",
            }
            sample_ws = []
            for p in projects_raw:
                pid = p["project_id"]
                linked_run = default_run_map.get(pid, "")
                if linked_run and not (get_runs_dir() / linked_run).exists():
                    linked_run = ""
                sample_ws.append(
                    {
                        "workspace_key": f"sample::{pid}",
                        "kind": "sample",
                        "project_id": pid,
                        "project_name": p["project_name"],
                        "workspace_path": p.get("workspace_path", ""),
                        "tools": p.get("source_tools", []),
                        "total_code_lines": p.get("total_code_lines", 0),
                        "linked_run_file": linked_run,
                        "readable": True,
                        "default_selected": pid != "PROJ-TOY-SCRIPT",
                    }
                )
            self._send_json(
                200,
                {
                    "local_workspaces": local_ws,
                    "sample_workspaces": sample_ws,
                },
            )
            return

        if path == "/api/load-run":
            fname = (qs.get("file") or [""])[0]
            safe_runs = get_runs_dir().resolve()
            target = (safe_runs / Path(fname).name).resolve()
            if not str(target).startswith(str(safe_runs)) or not target.is_file():
                self._send_json(404, {"error": f"未找到运行记录 {fname}"})
                return
            rec_dict = json.loads(target.read_text(encoding="utf-8"))
            self._send_json(200, rec_dict)
            return

        if path == "/api/trace":
            run_file = (qs.get("file") or [""])[0]
            decision_id = (qs.get("decision") or ["D-01"])[0]
            rec: RunRecord | None = None
            if run_file in self.server.latest_runs:
                rec = self.server.latest_runs[run_file]
            else:
                safe_runs = get_runs_dir().resolve()
                target = (safe_runs / Path(run_file).name).resolve()
                if str(target).startswith(str(safe_runs)) and target.is_file():
                    rec = RunRecord(**json.loads(target.read_text(encoding="utf-8")))
            if rec is None:
                self._send_json(404, {"error": "未找到对应的运行记录"})
                return
            ledger = ClaimEvidenceLedger(rec.active_constraints)
            ledger.evidences = rec.evidences
            ledger.claims = rec.claims
            ledger.messages = rec.messages
            ledger.control_records = rec.control_records
            ledger.final_report = rec.final_report
            try:
                tree = ledger.trace_decision(decision_id)
                self._send_json(200, tree)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/files/exports/"):
            rel = path[len("/files/exports/") :]
            self._send_file_whitelisted(get_exports_dir(), rel)
            return

        if path.startswith("/files/charts/"):
            rel = path[len("/files/charts/") :]
            self._send_file_whitelisted(get_charts_dir(), rel)
            return

        self._send_json(404, {"error": f"未知接口路径：{path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_post_json()

            if path == "/api/parse-jd":
                raw_text = str(body.get("jd_text") or "").strip()
                custom_title = str(body.get("jd_title") or "").strip()
                if not raw_text:
                    self._send_json(400, {"error": "请粘贴非空的招聘 JD 文本"})
                    return
                parsed_jd = VibeResumeToolbox().parse_custom_jd_text(raw_text=raw_text, custom_title=custom_title)
                self._send_json(200, {"parsed_jd": parsed_jd})
                return

            if path == "/api/chat-turn":
                project_bundle = body.get("project_bundle")
                user_message = str(body.get("user_message") or "").strip()
                if not isinstance(project_bundle, dict) or not user_message:
                    self._send_json(400, {"error": "请提供当前项目数据与发言内容"})
                    return
                constraints_dict = body.get("constraints") or {}
                existing_run = body.get("existing_run") if isinstance(body.get("existing_run"), dict) else None
                directed_target = str(body.get("directed_target") or "")

                llm, should_close = self._make_llm()
                toolbox = VibeResumeToolbox()
                try:
                    rec = handle_project_chat_turn(
                        llm=llm,
                        toolbox=toolbox,
                        project_bundle_dict=project_bundle,
                        user_message=user_message,
                        base_constraints_dict=constraints_dict,
                        existing_run_dict=existing_run,
                        directed_target=directed_target,
                    )
                finally:
                    if should_close and hasattr(llm, "close"):
                        llm.close()  # type: ignore[attr-defined]

                safe_pid = sanitize_filename_slug(rec.project_id, "session")
                fname = f"live_{safe_pid}_session.json"
                (get_runs_dir() / fname).write_text(rec.model_dump_json(indent=2), encoding="utf-8")
                self.server.latest_runs[rec.run_id] = rec
                self.server.latest_runs[fname] = rec
                out_dict = rec.model_dump()
                out_dict["saved_filename"] = fname
                self._send_json(200, out_dict)
                return

            if path == "/api/chat-turn-stream":
                project_bundle = body.get("project_bundle")
                user_message = str(body.get("user_message") or "").strip()
                if not isinstance(project_bundle, dict) or not user_message:
                    self._send_json(400, {"error": "请提供当前项目数据与发言内容"})
                    return
                constraints_dict = body.get("constraints") or {}
                existing_run = body.get("existing_run") if isinstance(body.get("existing_run"), dict) else None
                directed_target = str(body.get("directed_target") or "")

                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()

                def write_ndjson(evt: dict[str, Any]) -> None:
                    try:
                        line = (json.dumps(evt, ensure_ascii=False) + "\n").encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()
                    except Exception:
                        pass

                llm, should_close = self._make_llm()
                toolbox = VibeResumeToolbox()
                try:
                    rec = handle_project_chat_turn(
                        llm=llm,
                        toolbox=toolbox,
                        project_bundle_dict=project_bundle,
                        user_message=user_message,
                        base_constraints_dict=constraints_dict,
                        existing_run_dict=existing_run,
                        directed_target=directed_target,
                        on_event=write_ndjson,
                    )
                    safe_pid = sanitize_filename_slug(rec.project_id, "session")
                    fname = f"live_{safe_pid}_session.json"
                    (get_runs_dir() / fname).write_text(rec.model_dump_json(indent=2), encoding="utf-8")
                    self.server.latest_runs[rec.run_id] = rec
                    self.server.latest_runs[fname] = rec
                    out_dict = rec.model_dump()
                    out_dict["saved_filename"] = fname
                    write_ndjson({"type": "done", "run": out_dict})
                except Exception as stream_exc:
                    write_ndjson({"type": "error", "error": str(stream_exc)})
                finally:
                    if should_close and hasattr(llm, "close"):
                        llm.close()  # type: ignore[attr-defined]
                return

            if path == "/api/verify-experiment":
                bundle_dict = body.get("project_bundle")
                if not isinstance(bundle_dict, dict):
                    self._send_json(400, {"error": "缺少 project_bundle"})
                    return
                try:
                    res_data = verify_experiment_and_unlock(
                        toolbox=VibeResumeToolbox(),
                        bundle_dict=bundle_dict,
                        constraints_dict=body.get("constraints") or {},
                        exp_id=str(body.get("exp_id") or "EXP-01"),
                        target_skill=str(body.get("target_skill") or ""),
                        unlock_phrasing=str(body.get("unlock_phrasing") or ""),
                        user_note=str(body.get("user_note") or ""),
                        unlocked_skills=list(body.get("unlocked_skills") or []),
                        exp_notes=dict(body.get("exp_notes") or {}),
                        current_run_dict=body.get("current_run") if isinstance(body.get("current_run"), dict) else None,
                    )
                except ValueError as ve:
                    self._send_json(400, {"error": str(ve)})
                    return
                if res_data.get("updated_run"):
                    rec_obj = RunRecord(**res_data["updated_run"])
                    safe_pid = sanitize_filename_slug(rec_obj.project_id, "session")
                    fname = f"live_{safe_pid}_session.json"
                    (get_runs_dir() / fname).write_text(rec_obj.model_dump_json(indent=2), encoding="utf-8")
                    self.server.latest_runs[rec_obj.run_id] = rec_obj
                    self.server.latest_runs[fname] = rec_obj
                    res_data["updated_run"]["saved_filename"] = fname
                self._send_json(200, res_data)
                return

            if path == "/api/evaluate-answer":
                llm, should_close = self._make_llm()
                try:
                    eval_res = evaluate_mock_interview_answer(
                        llm=llm,
                        project_name=str(body.get("project_name") or ""),
                        target_skill=str(body.get("target_skill") or ""),
                        ownership_level=str(body.get("ownership_level") or "AI_DELEGATED"),
                        question=str(body.get("question") or ""),
                        safe_framework=str(body.get("safe_framework") or ""),
                        user_answer=str(body.get("user_answer") or ""),
                    )
                except ValueError as ve:
                    self._send_json(400, {"error": str(ve)})
                    return
                finally:
                    if should_close and hasattr(llm, "close"):
                        llm.close()  # type: ignore[attr-defined]
                self._send_json(200, eval_res)
                return

            if path == "/api/study-chat":
                llm, should_close = self._make_llm()
                try:
                    study_res = run_study_tutor_turn(
                        llm=llm,
                        project_name=str(body.get("project_name") or ""),
                        project_files=list(body.get("project_files") or []),
                        target_skill=str(body.get("target_skill") or ""),
                        exp_title=str(body.get("exp_title") or ""),
                        knowledge_points=list(body.get("knowledge_points") or []),
                        experiment_steps=list(body.get("experiment_steps") or []),
                        verification_criterion=str(body.get("verification_criterion") or ""),
                        history=list(body.get("history") or []),
                        user_message=str(body.get("user_message") or ""),
                    )
                except ValueError as ve:
                    self._send_json(400, {"error": str(ve)})
                    return
                finally:
                    if should_close and hasattr(llm, "close"):
                        llm.close()  # type: ignore[attr-defined]
                self._send_json(200, study_res)
                return

            if path == "/api/inspect-project":
                toolbox = VibeResumeToolbox()
                kind = str(body.get("kind") or "sample")
                if kind == "portfolio":
                    local_ws = _merge_discovered_and_imported_workspaces(max_per_tool=20)
                    selected_keys = set(body.get("selected_keys") or [])
                    if selected_keys:
                        chosen = [w for w in local_ws if w["workspace_key"] in selected_keys]
                        # Also allow checking built-in sample workspaces in portfolio
                        projects_raw = (_read_json_if_exists(get_data_dir() / "sample_projects.json") or {}).get("projects", [])
                        for p in projects_raw:
                            skey = f"sample::{p['project_id']}"
                            if skey in selected_keys:
                                chosen.append({"workspace_key": skey, "kind": "sample", "project_id": p["project_id"]})
                    else:
                        chosen = [w for w in local_ws if is_meaningful_default_workspace(w)]

                    if not chosen:
                        # Fallback to top 3 built-in engineering projects when running in an offline sandbox without readable local logs
                        chosen = [
                            {"workspace_key": "sample::PROJ-AGENT-HUB", "kind": "sample", "project_id": "PROJ-AGENT-HUB"},
                            {"workspace_key": "sample::PROJ-RAG-VIBE", "kind": "sample", "project_id": "PROJ-RAG-VIBE"},
                            {"workspace_key": "sample::PROJ-DATA-PIPE", "kind": "sample", "project_id": "PROJ-DATA-PIPE"},
                        ]
                    bundle = build_portfolio_bundle(
                        workspaces=chosen,
                        sample_resolver=toolbox.resolve_project_bundle,
                        portfolio_name=str(body.get("project_name") or "本机全量项目综合档案"),
                    )
                elif kind == "local":
                    raw_logs = [Path(p) for p in (body.get("log_paths") or []) if Path(p).exists()]
                    repo_str = str(body.get("repo_dir") or "").strip()
                    rdir = Path(repo_str) if (repo_str and Path(repo_str).exists() and Path(repo_str).is_dir()) else None
                    if not raw_logs and rdir is None:
                        self._send_json(403, {"error": "当前会话处于受保护路径，请在本机终端直接启动 python cli.py serve 读取完整日志"})
                        return
                    bundle = harvest_project_bundle(
                        project_name=str(body.get("project_name") or (rdir.name if rdir else "Local Project")),
                        log_paths=raw_logs[:8],
                        repo_dir=rdir,
                        project_id=str(body.get("project_id") or "LOCAL-WS"),
                    )
                else:
                    pid = str(body.get("project_id") or "PROJ-AGENT-HUB")
                    bundle = toolbox.resolve_project_bundle(pid)

                constraints = CareerConstraints(
                    target_role=str(body.get("target_role") or "auto"),
                    prep_days=int(body.get("prep_days") or 10),
                    hours_per_day=float(body.get("hours_per_day") or 2.0),
                    exclude_frontend_emphasis=bool(body.get("exclude_frontend_emphasis", False)),
                    custom_jd_title=str(body.get("custom_jd_title") or ""),
                    custom_jd_text=str(body.get("custom_jd_text") or ""),
                )

                f_res, _ = toolbox.analyze_project_forensics(bundle)
                f_art = ProjectForensicsArtifact(**f_res)
                unlocked_skills = list(body.get("unlocked_skills") or [])
                exp_notes = dict(body.get("exp_notes") or {})
                if unlocked_skills:
                    f_art = apply_unlocked_skills_to_forensics(f_art, unlocked_skills, exp_notes)
                j_res, _ = toolbox.match_jobs_and_visualize(
                    forensics=f_art,
                    constraints=constraints,
                    chart_prefix="instant_inspect",
                    render_charts=False,
                )
                eff_role = j_res["effective_recommended_role"]
                c_res, _ = toolbox.plan_capability_completion(
                    forensics=f_art,
                    target_role_key=eff_role,
                    constraints=constraints,
                )

                # Attach linked saved group-chat run if available (including recent live session on disk)
                linked_run = None
                linked_file = str(body.get("linked_run_file") or "")
                if not linked_file:
                    auto_live = f"live_{sanitize_filename_slug(bundle.project_id, 'session')}_session.json"
                    if (get_runs_dir() / auto_live).is_file():
                        linked_file = auto_live
                if linked_file:
                    run_p = (get_runs_dir() / Path(linked_file).name).resolve()
                    if str(run_p).startswith(str(get_runs_dir().resolve())) and run_p.is_file():
                        linked_run = json.loads(run_p.read_text(encoding="utf-8"))
                        linked_run["saved_filename"] = Path(linked_file).name

                self._send_json(
                    200,
                    {
                        "bundle": bundle.model_dump(),
                        "forensics": f_art.model_dump(),
                        "job_match": {
                            "requested_target_role": j_res["requested_target_role"],
                            "effective_recommended_role": j_res["effective_recommended_role"],
                            "effective_recommended_title": j_res["effective_recommended_title"],
                            "pivot_recommended": j_res["pivot_recommended"],
                            "pivot_reason": j_res["pivot_reason"],
                            "parsed_custom_jd": j_res["parsed_custom_jd"],
                            "catalog_total_evaluated": j_res["catalog_total_evaluated"],
                            "role_matches": [m.model_dump() for m in j_res["role_matches"]],
                            "radar_dimensions": j_res["radar_dimensions"],
                            "radar_honest_scores": j_res["radar_honest_scores"],
                            "radar_surface_scores": j_res["radar_surface_scores"],
                            "radar_target_scores": j_res["radar_target_scores"],
                        },
                        "completion_plan": {
                            "target_role": c_res["target_role"],
                            "prep_days": c_res["prep_days"],
                            "available_hours": c_res["available_hours"],
                            "total_planned_hours": c_res["total_planned_hours"],
                            "schedule_mode": c_res["schedule_mode"],
                            "high_risk_questions": [q.model_dump() for q in c_res["high_risk_questions"]],
                            "micro_experiments": [e.model_dump() for e in c_res["micro_experiments"]],
                            "backlog_experiments": [e.model_dump() for e in c_res.get("backlog_experiments", [])],
                            "deferred_topics": c_res["deferred_topics"],
                        },
                        "linked_run": linked_run,
                    },
                )
                return

            if path == "/api/import-workspace":
                preset = str(body.get("preset_fixture") or "").strip()
                custom_name = str(body.get("project_name") or "").strip()
                repo_dir_str = str(body.get("repo_dir") or "").strip()
                uploaded_files = list(body.get("uploaded_files") or [])

                log_paths: list[Path] = []
                rdir: Path | None = None

                if preset == "self_repo":
                    rdir = get_project_root()
                    if not custom_name:
                        custom_name = "VibeResume 自身源码库 (实时 AST 扫描)"
                elif preset == "codex_agy_raw":
                    f_dir = get_data_dir() / "log_fixtures"
                    log_paths.extend(
                        p for p in [f_dir / "codex_campusflow.jsonl.zst", f_dir / "antigravity_campusflow.jsonl"]
                        if p.is_file()
                    )
                    if not custom_name:
                        custom_name = "CampusFlow (Codex .zst + AGY 实时解压)"
                elif preset == "dsh_claude_raw":
                    f_dir = get_data_dir() / "log_fixtures"
                    log_paths.extend(
                        p for p in [f_dir / "dsh_docpulse.v4.jsonl.zstd", f_dir / "claude_docpulse.jsonl"]
                        if p.is_file()
                    )
                    if not custom_name:
                        custom_name = "DocPulse (DSH .zstd + Claude 实时解压)"

                if repo_dir_str:
                    cand_dir = Path(repo_dir_str).expanduser()
                    if not cand_dir.exists() or not cand_dir.is_dir():
                        self._send_json(400, {"error": f"指定的代码目录不存在或不可访问：{repo_dir_str}"})
                        return
                    rdir = cand_dir

                if uploaded_files:
                    uploads_dir = get_runs_dir() / "local_harvest_cache" / "uploads"
                    uploads_dir.mkdir(parents=True, exist_ok=True)
                    allowed_exts = (
                        ".v4.jsonl.zstd",
                        ".jsonl.zstd",
                        ".jsonl.zst",
                        ".zstd",
                        ".zst",
                        ".jsonl",
                        ".json",
                        ".md",
                    )
                    for idx, uf in enumerate(uploaded_files[:10]):
                        if not isinstance(uf, dict):
                            continue
                        orig_name = str(uf.get("filename") or f"session_{idx}.jsonl").strip()
                        b64_str = str(uf.get("content_b64") or "").strip()
                        if not b64_str:
                            continue
                        if "," in b64_str and b64_str.lower().startswith("data:"):
                            b64_str = b64_str.split(",", 1)[1]
                        raw_bytes = base64.b64decode(b64_str)
                        lower_orig = orig_name.lower()
                        matched_ext = next((ext for ext in allowed_exts if lower_orig.endswith(ext)), ".jsonl")
                        stem_part = orig_name[: max(1, len(orig_name) - len(matched_ext))]
                        safe_stem = sanitize_filename_slug(stem_part, f"upload_{idx}")
                        dest_path = uploads_dir / f"{safe_stem}{matched_ext}"
                        dest_path.write_bytes(raw_bytes)
                        log_paths.append(dest_path)

                if not log_paths and rdir is None:
                    self._send_json(400, {"error": "请上传至少一个会话日志文件（.jsonl/.zst/.zstd/.md）或填写有效的本地代码目录"})
                    return

                final_name = custom_name or (rdir.name if rdir else log_paths[0].name)
                safe_pid = "IMP-" + sanitize_filename_slug(final_name, "workspace")
                bundle = harvest_project_bundle(
                    project_name=final_name,
                    log_paths=log_paths,
                    repo_dir=rdir,
                    project_id=safe_pid,
                )
                if bundle.total_code_lines == 0 and len(bundle.turns) == 0:
                    self._send_json(400, {"error": "未从所选文件或目录中检出有效代码或对话轮次，请核对文件格式或目录路径"})
                    return

                ws_entry = {
                    "workspace_key": f"imported::{safe_pid}",
                    "kind": "local",
                    "imported": True,
                    "project_id": bundle.project_id,
                    "project_name": bundle.project_name,
                    "workspace_path": str(rdir) if rdir else "",
                    "tools": bundle.source_tools or ["local_ast_scan"],
                    "session_count": max(1, len(log_paths)),
                    "readable_log_paths": [str(p) for p in log_paths],
                    "all_log_paths": [str(p) for p in log_paths],
                    "total_log_bytes": sum(p.stat().st_size for p in log_paths if p.exists()),
                    "total_code_lines": bundle.total_code_lines,
                    "repo_exists": bool(rdir),
                    "readable": True,
                    "default_selected": True,
                }
                _save_imported_workspace(ws_entry)
                self._send_json(
                    200,
                    {
                        "workspace": ws_entry,
                        "file_count": len(bundle.files),
                        "turn_count": len(bundle.turns),
                        "total_code_lines": bundle.total_code_lines,
                        "detected_techs": bundle.detected_techs,
                    },
                )
                return

            if path == "/api/harvest-session":
                log_path_str = str(body.get("log_path") or "").strip()
                repo_dir_str = str(body.get("repo_dir") or "").strip()
                if not log_path_str:
                    self._send_json(400, {"error": "请提供 log_path"})
                    return
                lp = Path(log_path_str)
                if not lp.exists():
                    self._send_json(404, {"error": f"日志文件不存在：{log_path_str}"})
                    return
                rdir = Path(repo_dir_str) if repo_dir_str else None
                bundle = harvest_project_bundle(
                    project_name=str(body.get("project_name") or (rdir.name if rdir else lp.stem)),
                    log_paths=[lp],
                    repo_dir=rdir,
                )
                self._send_json(200, {"bundle": bundle.model_dump()})
                return

            if path == "/api/run-agent":
                agent_key = str(body.get("agent") or "forensics").lower().strip()
                payload = body.get("input") or {}
                llm, should_close = self._make_llm()
                toolbox = VibeResumeToolbox()
                try:
                    if agent_key == "forensics":
                        art, _ = ForensicsAgent(llm, toolbox).run_standalone(payload)
                        val = validate_forensics_output(art, payload)
                    elif agent_key == "jobmatch":
                        art, _ = JobMatchAgent(llm, toolbox).run_standalone(payload)
                        val = validate_job_match_output(art, payload)
                    elif agent_key == "coach":
                        art, _ = CoachAgent(llm, toolbox).run_standalone(payload)
                        val = validate_coach_output(art, payload)
                    elif agent_key == "resume":
                        art, _ = ResumeAgent(llm, toolbox).run_standalone(payload)
                        val = validate_resume_output(art, payload)
                    else:
                        self._send_json(400, {"error": f"未知智能体：{agent_key}"})
                        return
                    usage = llm.total_usage.model_dump()
                    usage["tool_calls"] = toolbox.tool_calls_count
                finally:
                    if should_close and hasattr(llm, "close"):
                        llm.close()  # type: ignore[attr-defined]

                self._send_json(
                    200,
                    {
                        "agent": agent_key,
                        "artifact": art.model_dump(),
                        "validation": val.model_dump(),
                        "usage": usage,
                    },
                )
                return

            if path == "/api/run-chat":
                strategy = str(body.get("strategy") or "dynamic").lower()
                scenario = body.get("scenario")
                if not isinstance(scenario, dict):
                    self._send_json(400, {"error": "缺少合法的 scenario 对象"})
                    return
                llm, should_close = self._make_llm()
                toolbox = VibeResumeToolbox()
                try:
                    if strategy.startswith("dyn"):
                        rec = DynamicOrchestrator(llm, toolbox).run(scenario)
                    else:
                        rec = FixedRoundRobinOrchestrator(llm, toolbox).run(scenario)
                finally:
                    if should_close and hasattr(llm, "close"):
                        llm.close()  # type: ignore[attr-defined]

                safe_sid = sanitize_filename_slug(rec.scenario_id, "run")
                fname = f"{safe_sid}_{'dynamic' if strategy.startswith('dyn') else 'baseline'}_web.json"
                (get_runs_dir() / fname).write_text(rec.model_dump_json(indent=2), encoding="utf-8")
                self.server.latest_runs[rec.run_id] = rec
                self.server.latest_runs[fname] = rec
                out_dict = rec.model_dump()
                out_dict["saved_filename"] = fname
                self._send_json(200, out_dict)
                return

            self._send_json(404, {"error": f"未知 POST 路径：{path}"})
        except Exception as exc:
            self._send_json(
                500,
                {
                    "error": str(exc),
                    "trace": traceback.format_exc()[-800:],
                },
            )


def run_web_server(host: str = "127.0.0.1", port: int = 8010, llm_factory: Any = None) -> None:
    server = VibeResumeHTTPServer((host, port), VibeResumeRequestHandler, llm_factory=llm_factory)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
