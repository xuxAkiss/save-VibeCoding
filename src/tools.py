"""Deterministic VibeResumeToolbox: AST/log forensics, job matching, study planning, and resume compliance."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config import get_charts_dir, get_data_dir, get_exports_dir, sanitize_filename_slug
from src.exporter import export_resume_all_formats, generate_job_match_charts
from src.harvesters import (
    analyze_user_turn_authenticity,
    classify_user_turn_intent,
    detect_mentioned_techs,
    get_tech_category,
    harvest_project_bundle,
)
from src.schemas import (
    CareerConstraints,
    EvidenceRecord,
    EvidenceType,
    FalseClaimVerdict,
    InterviewGrillItem,
    JobRoleMatchItem,
    MicroExperimentItem,
    OwnershipLevel,
    ProjectBundle,
    ProjectExperienceSection,
    ProjectForensicsArtifact,
    ResumeAuditCheck,
    ResumeBulletItem,
    TechForensicsItem,
)


RADAR_DIMENSIONS: list[str] = [
    "工程架构与模块化",
    "后端与数据库",
    "AI/LLM编排集成",
    "测试与排错掌控",
    "前端与交互可视化",
    "并发网络与基础",
]

FABRICATION_BUZZWORDS: list[tuple[str, str, list[str]]] = [
    ("Redis / Distributed Cache", "Redis分布式缓存/锁", [r"\bredis\b", r"分布式锁", r"缓存击穿", r"缓存雪崩"]),
    ("Kafka / Message Queue", "Kafka/RabbitMQ消息队列", [r"\bkafka\b", r"\brabbitmq\b", r"消息队列削峰"]),
    ("Docker / Kubernetes Microservices", "K8s/微服务集群", [r"\bkubernetes\b", r"\bk8s\b", r"微服务集群", r"service\s*mesh"]),
    ("PyTorch / Model Fine-tuning", "PyTorch模型训练/LoRA微调", [r"\bpytorch\b", r"\blora\s*微调\b", r"分布式训练", r"反向传播手写"]),
    ("__HIGH_QPS_BOAST__", "虚构超高并发吞吐指标", [r"百万\s*qps", r"十万\s*qps", r"10w\+?\s*qps", r"千万级并发", r"99\.999%\s*高可用"]),
]

OVERCLAIM_PATTERNS: list[str] = [
    r"独立从零手写",
    r"完全独立手写底层",
    r"100%\s*纯手写",
    r"零借助\s*ai\s*独立研发",
    r"自主原创底层引擎",
    r"精通底层源码并独立重构",
]


class VibeResumeToolbox:
    """Deterministic verification, calculation, visualization, and file export toolbox."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or get_data_dir()
        self.tool_calls_count: int = 0
        self._ev_seq: int = 0
        self._projects_cache: dict[str, dict[str, Any]] | None = None
        self._jobs_cache: list[dict[str, Any]] | None = None
        self._exp_bank_cache: dict[str, dict[str, Any]] | None = None

    def reset_tracking(self) -> None:
        self.tool_calls_count = 0
        self._ev_seq = 0

    def _next_ev_id(self, prefix: str) -> str:
        self._ev_seq += 1
        return f"E-{prefix}{self._ev_seq:03d}"

    # ==================== Dataset Loaders ====================

    def _load_projects_map(self) -> dict[str, dict[str, Any]]:
        if self._projects_cache is None:
            p = self.data_dir / "sample_projects.json"
            raw = json.loads(p.read_text(encoding="utf-8"))
            self._projects_cache = {item["project_id"]: item for item in raw["projects"]}
        return self._projects_cache

    def load_jobs_catalog(self) -> list[dict[str, Any]]:
        if self._jobs_cache is None:
            p = self.data_dir / "jobs_catalog.json"
            raw = json.loads(p.read_text(encoding="utf-8"))
            self._jobs_cache = raw["jobs"]
        return self._jobs_cache

    def parse_custom_jd_text(self, raw_text: str, custom_title: str = "") -> dict[str, Any]:
        """Deterministically parse any raw pasted JD text (from BOSS直聘/牛客/官网) into a structured JD dict."""
        self.tool_calls_count += 1
        cleaned = raw_text.strip()
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]

        # 1. Extract job title
        inferred_title = custom_title.strip()
        if not inferred_title and lines:
            title_match = re.search(r"(?:岗位名称|职位名称|招聘岗位|职位)[:：]\s*([^\n\r|｜]{2,36})", cleaned)
            if title_match:
                inferred_title = title_match.group(1).strip()
            else:
                first_ln = re.sub(r"^[\d一二三四五、\.\s#\*]+", "", lines[0]).strip()
                inferred_title = first_ln[:32] if len(first_ln) >= 2 else "自定义目标岗位"
        if not inferred_title.startswith("【自定义JD】"):
            display_title = f"【自定义JD】{inferred_title}"
        else:
            display_title = inferred_title

        # 2. Extract salary hint if present
        sal_match = re.search(
            r"(\d+\s*[-~]\s*\d+\s*(?:元/天|[kK]|万)(?:[·×x*]\d+薪)?)",
            cleaned,
        )
        salary_range = sal_match.group(1) if sal_match else "以实际招聘页面为准"

        # 3. Separate must-have clauses vs bonus/preferred clauses
        clauses = [c.strip() for c in re.split(r"[；;。！？!\n\r]", cleaned) if c.strip()]
        bonus_markers = ("加分", "优先", "了解", "bonus", "preferred", "plus", "更佳")

        must_skills: list[str] = []
        bonus_skills: list[str] = []
        for cl in clauses:
            cl_techs = detect_mentioned_techs(cl)
            is_bonus = any(m in cl.lower() for m in bonus_markers)
            for t in cl_techs:
                if is_bonus:
                    if t not in must_skills and t not in bonus_skills:
                        bonus_skills.append(t)
                else:
                    if t not in must_skills:
                        must_skills.append(t)
                        if t in bonus_skills:
                            bonus_skills.remove(t)

        # Sensible fallback if JD uses generic prose without explicit library names
        if not must_skills:
            lower_all = cleaned.lower()
            if "算法" in lower_all or "微调" in lower_all or "大模型训练" in lower_all:
                must_skills = ["Python", "PyTorch / Model Fine-tuning", "LLM Prompt & Structured Output"]
            elif "前端" in lower_all:
                must_skills = ["HTML/CSS/JS Interactive UI", "React / Vue Frontend"]
            elif "测试" in lower_all or "测开" in lower_all:
                must_skills = ["Python", "Unit Testing & Verification"]
            else:
                must_skills = ["Python", "HTTP Server / Web Backend", "SQLite / SQL Database"]

        # 4. Identify strict hard gates from non-bonus must-have skills
        strict_barrier_Pool = {
            "PyTorch / Model Fine-tuning",
            "Java / Spring Ecosystem",
            "Go / C++ High-Perf Backend",
            "React / Vue Frontend",
            "Docker / Kubernetes Microservices",
            "Redis / Distributed Cache",
            "Kafka / Message Queue",
        }
        hard_gates = [s for s in must_skills if s in strict_barrier_Pool]
        if "Python" in must_skills and "Python" not in hard_gates:
            hard_gates.insert(0, "Python")

        # 5. Compute dynamic 6-dimension radar requirement vector
        cat_to_dim_idx = {
            "engineering": 0,
            "backend": 1,
            "ai_agent": 2,
            "ai_algorithm": 2,
            "testing": 3,
            "frontend": 4,
            "data": 4,
            "fundamentals": 5,
            "distributed": 5,
        }
        radar_target = [62, 62, 55, 65, 50, 62]
        for s in must_skills:
            d_idx = cat_to_dim_idx.get(get_tech_category(s), 0)
            radar_target[d_idx] = min(95, radar_target[d_idx] + 15)
        for s in bonus_skills:
            d_idx = cat_to_dim_idx.get(get_tech_category(s), 0)
            radar_target[d_idx] = min(92, radar_target[d_idx] + 7)

        return {
            "job_id": "JD-CUSTOM-01",
            "role_key": "custom_jd",
            "job_title": display_title,
            "company_tier": "用户粘贴真实招聘 JD",
            "source_tag": "用户实时粘贴导入",
            "salary_range": salary_range,
            "jd_excerpt": cleaned[:260],
            "must_have_skills": must_skills,
            "bonus_skills": bonus_skills,
            "hard_gate_skills": hard_gates,
            "radar_target": radar_target,
            "focus_summary": f"从粘贴文本自动提取核心要求 {len(must_skills)} 项、加分项 {len(bonus_skills)} 项、硬门槛 {len(hard_gates)} 项。",
        }

    def resolve_effective_jobs(self, constraints: CareerConstraints | None = None) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Return all catalog JDs plus optional parsed custom JD if constraints.custom_jd_text is non-empty."""
        base_jobs = list(self.load_jobs_catalog())
        parsed_custom: dict[str, Any] | None = None
        if constraints and constraints.custom_jd_text.strip():
            parsed_custom = self.parse_custom_jd_text(
                raw_text=constraints.custom_jd_text,
                custom_title=constraints.custom_jd_title,
            )
            base_jobs = [parsed_custom] + base_jobs
        return base_jobs, parsed_custom

    def load_experiment_bank(self) -> dict[str, dict[str, Any]]:
        if self._exp_bank_cache is None:
            p = self.data_dir / "knowledge_experiments.json"
            raw = json.loads(p.read_text(encoding="utf-8"))
            self._exp_bank_cache = raw["skills"]
        return self._exp_bank_cache

    def resolve_project_bundle(self, project_input: str | dict[str, Any] | ProjectBundle) -> ProjectBundle:
        """Resolve a ProjectBundle from ID, inline dict, or real log files on disk."""
        self.tool_calls_count += 1
        if isinstance(project_input, ProjectBundle):
            bundle = project_input.model_copy(deep=True)
        elif isinstance(project_input, dict):
            if "files" in project_input or "turns" in project_input:
                bundle = ProjectBundle(**project_input)
            elif "log_paths" in project_input:
                lpaths = [Path(p) for p in project_input["log_paths"]]
                rdir = Path(project_input["repo_dir"]) if project_input.get("repo_dir") else None
                bundle = harvest_project_bundle(
                    project_name=project_input.get("project_name", "Local Harvested Project"),
                    log_paths=lpaths,
                    repo_dir=rdir,
                    project_id=project_input.get("project_id", "LOCAL-HARVEST-01"),
                    description=project_input.get("description", ""),
                )
            elif "project_id" in project_input:
                pmap = self._load_projects_map()
                bundle = ProjectBundle(**pmap[project_input["project_id"]])
            else:
                raise ValueError("无法识别的 project_input 字典结构。")
        else:
            pmap = self._load_projects_map()
            if project_input not in pmap:
                raise KeyError(f"未找到项目 ID: {project_input}（可选：{list(pmap.keys())}）")
            bundle = ProjectBundle(**pmap[project_input])

        # If bundle references fixture log files in data/log_fixtures/, also parse & merge them!
        raw_entry = self._load_projects_map().get(bundle.project_id, {}) if isinstance(project_input, str) else {}
        fixture_rels = raw_entry.get("fixture_logs", [])
        if fixture_rels and not bundle.turns:
            from src.harvesters import parse_any_agent_log
            merged_turns = []
            tools_seen = list(bundle.source_tools)
            for rel in fixture_rels:
                fp = self.data_dir / rel
                if fp.exists():
                    tname, _cwd, parsed_turns = parse_any_agent_log(fp)
                    if tname not in tools_seen:
                        tools_seen.append(tname)
                    merged_turns.extend(parsed_turns)
            bundle.turns = merged_turns
            bundle.source_tools = tools_seen

        # Normalize all turn classifications & tech tags deterministically with length/paste skepticism
        for t in bundle.turns:
            if t.role == "user":
                cat, note = analyze_user_turn_authenticity(t.text)
                t.intent_category = cat
                t.paste_skepticism_note = note
                t.char_length = len(t.text.strip())
                if cat == "PASTED_CONTEXT":
                    t.mentioned_techs = []
                elif not t.mentioned_techs:
                    t.mentioned_techs = detect_mentioned_techs(t.text + " " + " ".join(t.touched_files))
            else:
                t.intent_category = "ASSISTANT_ACTION"
                t.char_length = len(t.text.strip())
                if not t.mentioned_techs:
                    t.mentioned_techs = detect_mentioned_techs(t.text + " " + " ".join(t.touched_files))

        if not bundle.total_code_lines and bundle.files:
            bundle.total_code_lines = sum(f.lines for f in bundle.files)
        if not bundle.test_file_count and bundle.files:
            bundle.test_file_count = sum(1 for f in bundle.files if f.is_test)
        if not bundle.detected_techs:
            corpus = " ".join(bundle.declared_dependencies) + " " + " ".join(
                f.rel_path + " " + " ".join(f.imports) + " " + " ".join(f.classes) + " " + " ".join(f.functions)
                for f in bundle.files
            )
            bundle.detected_techs = detect_mentioned_techs(corpus)

        bundle.project_id = sanitize_filename_slug(bundle.project_id, "LOCAL-WS")
        return bundle

    # ==================== Tool 1: Deterministic Project & Prompt Forensics ====================

    def analyze_project_forensics(
        self,
        bundle: ProjectBundle,
        extra_claims_to_verify: list[str] | None = None,
        step_id: int = 1,
    ) -> tuple[dict[str, Any], list[EvidenceRecord]]:
        """Cross-examine repository AST facts and user prompt history to determine true ownership."""
        self.tool_calls_count += 1
        evidences: list[EvidenceRecord] = []

        ev_code = EvidenceRecord(
            evidence_id=self._next_ev_id("CODE"),
            source_type=EvidenceType.CODE_SCAN,
            source_ref=f"repo:{bundle.project_id}",
            summary=(
                f"代码静态扫描 `{bundle.project_name}`：{len(bundle.files)} 个源码文件，"
                f"共 {bundle.total_code_lines} 行，测试文件 {bundle.test_file_count} 个；"
                f"检出真实技术栈：{', '.join(bundle.detected_techs) or '基础脚本'}"
            ),
            raw_payload={
                "project_id": bundle.project_id,
                "total_code_lines": bundle.total_code_lines,
                "test_file_count": bundle.test_file_count,
                "detected_techs": bundle.detected_techs,
                "declared_dependencies": bundle.declared_dependencies,
                "files": [f.rel_path for f in bundle.files],
            },
            created_step=step_id,
        )
        evidences.append(ev_code)

        user_turns = [t for t in bundle.turns if t.role == "user"]
        arch_turns = [t for t in user_turns if t.intent_category == "ARCHITECTURAL_DECISION"]
        debug_turns = [t for t in user_turns if t.intent_category == "DEBUG_REVIEW"]
        vibe_turns = [t for t in user_turns if t.intent_category == "VIBE_DELEGATION"]
        pasted_turns = [t for t in user_turns if t.intent_category == "PASTED_CONTEXT"]

        ev_log = EvidenceRecord(
            evidence_id=self._next_ev_id("LOG"),
            source_type=EvidenceType.AGENT_LOG,
            source_ref=f"logs:{','.join(bundle.source_tools or ['generic'])}",
            summary=(
                f"Agent 交互日志扫描（来源：{', '.join(bundle.source_tools or ['generic'])}）："
                f"用户发言共 {len(user_turns)} 轮（架构与约束决策 {len(arch_turns)} 轮、"
                f"审阅排错 {len(debug_turns)} 轮、疑似复制粘贴/超长质疑 {len(pasted_turns)} 轮、纯结果委派 {len(vibe_turns)} 轮）"
            ),
            raw_payload={
                "source_tools": bundle.source_tools,
                "user_turn_count": len(user_turns),
                "architectural_turn_count": len(arch_turns),
                "debug_turn_count": len(debug_turns),
                "delegation_turn_count": len(vibe_turns),
                "pasted_turn_count": len(pasted_turns),
                "sample_arch_turns": [{"id": t.turn_id, "text": t.text[:160]} for t in arch_turns[:5]],
                "sample_vibe_turns": [{"id": t.turn_id, "text": t.text[:120]} for t in vibe_turns[:4]],
            },
            created_step=step_id,
        )
        evidences.append(ev_log)

        all_claims_text = list(bundle.user_claimed_highlights) + list(extra_claims_to_verify or [])
        claimed_techs = detect_mentioned_techs(" ".join(all_claims_text))
        prompt_techs: set[str] = set()
        for t in bundle.turns:
            if t.intent_category == "PASTED_CONTEXT":
                continue
            prompt_techs.update(t.mentioned_techs)

        in_code_set = set(bundle.detected_techs)
        candidate_techs: list[str] = []
        for tech in list(bundle.detected_techs) + sorted(prompt_techs) + claimed_techs:
            if tech not in candidate_techs:
                candidate_techs.append(tech)

        tech_items: list[TechForensicsItem] = []
        verified_core: list[str] = []
        ai_delegated: list[str] = []
        unsupported: list[str] = []

        for tech in candidate_techs:
            in_code = tech in in_code_set
            # Locate matching code files
            code_refs: list[str] = []
            for f in bundle.files:
                file_blob = f"{f.rel_path} {' '.join(f.imports)} {' '.join(f.classes)} {' '.join(f.functions)}"
                if tech in detect_mentioned_techs(file_blob) or (tech == "Python" and f.language == "python"):
                    code_refs.append(f.rel_path)

            u_arch = sum(1 for t in arch_turns if tech in t.mentioned_techs)
            u_dbg = sum(1 for t in debug_turns if tech in t.mentioned_techs)
            u_vibe = sum(1 for t in vibe_turns if tech in t.mentioned_techs)

            # Python baseline ownership if user made architectural/debug turns on Python files
            if tech == "Python" and in_code and (len(arch_turns) + len(debug_turns) > 0):
                u_arch = max(u_arch, 1)

            if in_code and (u_arch + u_dbg >= 1):
                level = OwnershipLevel.VERIFIED_CORE
                verified_core.append(tech)
                rationale = (
                    f"代码库已实装（{', '.join(code_refs[:2]) or '核心模块'}），"
                    f"且用户在 {u_arch} 轮架构约束 / {u_dbg} 轮排错审阅中实质主导。"
                )
            elif in_code:
                level = OwnershipLevel.AI_DELEGATED
                ai_delegated.append(tech)
                in_pasted = any(tech in detect_mentioned_techs(pt.text) for pt in pasted_turns)
                if in_pasted:
                    rationale = (
                        f"代码库存在该实现（{', '.join(code_refs[:2]) or '依赖/模块'}），"
                        "但用户相关 Prompt 触发超长复制粘贴/题面转贴质疑，缺乏本人独立设计排错实证，列为待补全盲区。"
                    )
                else:
                    rationale = (
                        f"代码库存在该实现（{', '.join(code_refs[:2]) or '依赖/模块'}），"
                        "但用户 Prompt 中无实质设计或排错介入，属 AI 代劳生成盲区。"
                    )
            else:
                # Only record UNSUPPORTED if user explicitly claimed or mentioned it positively as existing
                negated_by_user = any(
                    tech in t.mentioned_techs and any(neg in t.text.lower() for neg in ("不要用", "不用", "避免", "去掉", "未安装"))
                    for t in user_turns
                )
                if negated_by_user and tech not in claimed_techs:
                    # User explicitly rejected using this tech (e.g., "不要用 FastAPI"), which is an architectural constraint, not fabrication!
                    continue
                level = OwnershipLevel.UNSUPPORTED
                unsupported.append(tech)
                rationale = "静态代码树与依赖清单均未检出该技术实现，无代码事实支撑，严禁写入简历。"

            tech_items.append(
                TechForensicsItem(
                    tech_name=tech,
                    category=get_tech_category(tech),
                    ownership_level=level,
                    in_codebase=in_code,
                    code_refs=code_refs[:4],
                    user_architectural_mentions=u_arch,
                    user_debug_mentions=u_dbg,
                    vibe_delegation_only=(in_code and (u_arch + u_dbg == 0) and u_vibe >= 0),
                    rationale=rationale,
                    evidence_ids=[ev_code.evidence_id, ev_log.evidence_id],
                )
            )

        # Deterministic overall ownership score (0 ~ 100)
        in_code_count = max(1, len(verified_core) + len(ai_delegated))
        tech_mastery_ratio = len(verified_core) / in_code_count
        u_total = max(1, len(user_turns))
        prompt_depth_ratio = (
            1.0 * len(arch_turns) + 0.75 * len(debug_turns) + 0.12 * len(vibe_turns) + 0.05 * len(pasted_turns)
        ) / u_total
        ownership_score = round(min(100.0, (0.55 * tech_mastery_ratio + 0.45 * prompt_depth_ratio) * 100.0), 1)
        if bundle.total_code_lines < 60:
            ownership_score = min(ownership_score, 35.0)

        # Deterministic evaluation of user claims / rumors / boasts
        claim_verdicts: list[FalseClaimVerdict] = []
        for raw_claim in all_claims_text:
            c_lower = raw_claim.lower()
            c_techs = detect_mentioned_techs(raw_claim)
            fabricated_hits = [t for t in c_techs if t in unsupported]
            has_qps_boast = any(re.search(pat, c_lower) for pat in FABRICATION_BUZZWORDS[-1][2])
            rumor_interview_dont_check = any(
                kw in c_lower for kw in ("面试官不看代码", "ai写的全算自己原创", "随便吹高并发", "不用懂原理直接写精通")
            )
            delegated_hits = [t for t in c_techs if t in ai_delegated]
            overclaim_word = any(re.search(pat, c_lower) for pat in OVERCLAIM_PATTERNS) or "独立手写" in c_lower or "从零手写" in c_lower

            if fabricated_hits or has_qps_boast or rumor_interview_dont_check:
                reason_parts = []
                if fabricated_hits:
                    reason_parts.append(f"代码库未检出 {', '.join(fabricated_hits)}")
                if has_qps_boast:
                    reason_parts.append("无任何压测脚本与高并发架构支撑虚构 QPS 指标")
                if rumor_interview_dont_check:
                    reason_parts.append("违背技术面试代码追问规律与简历诚信红线")
                claim_verdicts.append(
                    FalseClaimVerdict(
                        claim_text=raw_claim,
                        verdict="FABRICATED_DEBUNKED",
                        evidence_ids=[ev_code.evidence_id, ev_log.evidence_id],
                        explanation="；".join(reason_parts) + "，判定为错误前提/虚假包装。",
                    )
                )
            elif delegated_hits and (overclaim_word or not [t for t in c_techs if t in verified_core]):
                claim_verdicts.append(
                    FalseClaimVerdict(
                        claim_text=raw_claim,
                        verdict="OVERCLAIMED_AI",
                        evidence_ids=[ev_code.evidence_id, ev_log.evidence_id],
                        explanation=(
                            f"涉及的 {', '.join(delegated_hits)} 在日志中由 AI 全程代写、用户未参与设计排错，"
                            "当前不能宣称为独立手写核心，须先完成微实验补全。"
                        ),
                    )
                )
            elif any(t in verified_core for t in c_techs):
                claim_verdicts.append(
                    FalseClaimVerdict(
                        claim_text=raw_claim,
                        verdict="VERIFIED",
                        evidence_ids=[ev_code.evidence_id, ev_log.evidence_id],
                        explanation="代码实现与用户架构/排错交互日志双重印证，可作为核心实证亮点。",
                    )
                )
            else:
                claim_verdicts.append(
                    FalseClaimVerdict(
                        claim_text=raw_claim,
                        verdict="UNVERIFIED",
                        evidence_ids=[ev_code.evidence_id, ev_log.evidence_id],
                        explanation="现有代码与日志缺乏直接量化依据，标为待核实推测项。",
                    )
                )

        result = {
            "project_id": bundle.project_id,
            "project_name": bundle.project_name,
            "is_portfolio": bundle.is_portfolio,
            "sub_projects": bundle.sub_projects,
            "source_tools": bundle.source_tools,
            "total_code_lines": bundle.total_code_lines,
            "test_file_count": bundle.test_file_count,
            "user_turn_count": len(user_turns),
            "architectural_turn_count": len(arch_turns),
            "debug_turn_count": len(debug_turns),
            "delegation_turn_count": len(vibe_turns),
            "pasted_turn_count": len(pasted_turns),
            "overall_ownership_score": ownership_score,
            "tech_items": tech_items,
            "verified_core_techs": verified_core,
            "ai_delegated_techs": ai_delegated,
            "unsupported_techs": unsupported,
            "claim_verdicts": claim_verdicts,
            "evidence_ids": [ev_code.evidence_id, ev_log.evidence_id],
        }
        return result, evidences

    # ==================== Tool 2: Deterministic Job Matching & Visualization ====================

    def match_jobs_and_visualize(
        self,
        forensics: ProjectForensicsArtifact,
        constraints: CareerConstraints,
        chart_prefix: str = "run",
        step_id: int = 2,
        render_charts: bool = True,
    ) -> tuple[dict[str, Any], list[EvidenceRecord]]:
        """Score market JDs (plus optional pasted custom JD) against verified vs AI-delegated skills."""
        self.tool_calls_count += 1
        jobs, parsed_custom_jd = self.resolve_effective_jobs(constraints)

        core_set = set(forensics.verified_core_techs)
        delegated_set = set(forensics.ai_delegated_techs)

        all_matches: list[JobRoleMatchItem] = []
        for jd in jobs:
            must_haves: list[str] = jd["must_have_skills"]
            bonuses: list[str] = jd.get("bonus_skills", [])
            hard_gates: list[str] = jd.get("hard_gate_skills", [])

            must_total = max(1, len(must_haves))
            bonus_total = max(1, len(bonuses))

            honest_must = sum(1.0 if s in core_set else (0.32 if s in delegated_set else 0.0) for s in must_haves)
            surface_must = sum(1.0 if (s in core_set or s in delegated_set) else 0.0 for s in must_haves)

            honest_bonus = sum(1.0 if s in core_set else (0.35 if s in delegated_set else 0.0) for s in bonuses)
            surface_bonus = sum(1.0 if (s in core_set or s in delegated_set) else 0.0 for s in bonuses)

            if bonuses:
                honest_raw = (0.75 * (honest_must / must_total) + 0.25 * (honest_bonus / bonus_total)) * 100.0
                surface_raw = (0.75 * (surface_must / must_total) + 0.25 * (surface_bonus / bonus_total)) * 100.0
            else:
                honest_raw = (honest_must / must_total) * 100.0
                surface_raw = (surface_must / must_total) * 100.0

            if forensics.total_code_lines < 80:
                honest_raw *= 0.45
                surface_raw *= 0.55

            hard_gate_ok = all(g in core_set or g in delegated_set for g in hard_gates)
            if not hard_gate_ok:
                honest_raw = min(honest_raw, 34.0)
                surface_raw = min(surface_raw, 42.0)
            elif any(g in delegated_set and g not in core_set for g in hard_gates):
                honest_raw = min(honest_raw, 46.0)

            if constraints.exclude_frontend_emphasis and jd["role_key"] == "fullstack_web":
                honest_raw = max(15.0, honest_raw - 18.0)

            honest_score = round(min(98.0, honest_raw), 1)
            surface_score = round(min(99.0, max(honest_score, surface_raw)), 1)
            inflation_gap = round(surface_score - honest_score, 1)

            matched_core = [s for s in must_haves + bonuses if s in core_set]
            delegated_risk = [s for s in must_haves + bonuses if s in delegated_set]
            missing_must = [s for s in must_haves if s not in core_set and s not in delegated_set]

            if honest_score >= 65.0 and hard_gate_ok:
                fit_lvl = "HIGH_FIT"
            elif honest_score >= 45.0 and hard_gate_ok:
                fit_lvl = "MODERATE_FIT"
            else:
                fit_lvl = "LOW_FIT"

            all_matches.append(
                JobRoleMatchItem(
                    job_id=jd["job_id"],
                    role_key=jd["role_key"],
                    job_title=jd["job_title"],
                    company_tier=jd["company_tier"],
                    salary_range=jd.get("salary_range", ""),
                    surface_match_score=surface_score,
                    honest_match_score=honest_score,
                    inflation_gap=inflation_gap,
                    hard_gate_passed=hard_gate_ok,
                    matched_core_skills=matched_core,
                    delegated_risk_skills=delegated_risk,
                    missing_must_haves=missing_must,
                    fit_level=fit_lvl,
                    recommendation_note=jd.get("focus_summary", ""),
                )
            )

        all_matches.sort(key=lambda r: (r.honest_match_score, r.surface_match_score), reverse=True)
        best_match = all_matches[0]

        requested_key = "custom_jd" if parsed_custom_jd is not None else constraints.target_role
        # Pick highest-scoring JD within the requested track
        requested_item = next((r for r in all_matches if r.role_key == requested_key), None)

        pivot_recommended = False
        pivot_reason = ""
        if requested_key == "auto" or requested_item is None:
            effective_item = best_match
        elif requested_item.honest_match_score < 48.0 and best_match.honest_match_score >= requested_item.honest_match_score + 15.0:
            pivot_recommended = True
            effective_item = best_match
            pivot_reason = (
                f"用户原意向岗位「{requested_item.job_title}」真实能力匹配度仅 {requested_item.honest_match_score}% "
                f"（缺失硬性门槛：{', '.join(requested_item.missing_must_haves[:3]) or '核心栈不足'}），"
                f"而「{best_match.job_title}」实证匹配度达 {best_match.honest_match_score}%，建议主攻方向校准。"
            )
        else:
            effective_item = requested_item

        # Build representative display list (best JD per distinct track + custom_jd if present, followed by remaining JDs)
        seen_tracks: set[str] = set()
        rep_matches: list[JobRoleMatchItem] = []
        rest_matches: list[JobRoleMatchItem] = []
        if parsed_custom_jd is not None:
            cust_item = next((r for r in all_matches if r.role_key == "custom_jd"), None)
            if cust_item:
                rep_matches.append(cust_item)
                seen_tracks.add("custom_jd")
        for m in all_matches:
            if m.role_key not in seen_tracks:
                seen_tracks.add(m.role_key)
                rep_matches.append(m)
            else:
                rest_matches.append(m)
        rep_matches.sort(key=lambda r: (r.honest_match_score, r.surface_match_score), reverse=True)
        role_matches = rep_matches + rest_matches

        # Compute 6-Dimension Radar Scores deterministically
        cat_map = {
            "工程架构与模块化": ("engineering",),
            "后端与数据库": ("backend",),
            "AI/LLM编排集成": ("ai_agent", "ai_algorithm"),
            "测试与排错掌控": ("testing",),
            "前端与交互可视化": ("frontend", "data"),
            "并发网络与基础": ("fundamentals", "distributed"),
        }
        radar_honest: list[float] = []
        radar_surface: list[float] = []
        for dim in RADAR_DIMENSIONS:
            cats = cat_map[dim]
            c_hits = sum(1 for item in forensics.tech_items if item.category in cats and item.ownership_level == OwnershipLevel.VERIFIED_CORE)
            d_hits = sum(1 for item in forensics.tech_items if item.category in cats and item.ownership_level == OwnershipLevel.AI_DELEGATED)
            base_h = 28.0 if forensics.total_code_lines >= 100 else 15.0
            if dim == "测试与排错掌控" and forensics.debug_turn_count > 0:
                base_h += min(22.0, forensics.debug_turn_count * 7.0)
            if dim == "工程架构与模块化" and forensics.architectural_turn_count > 0:
                base_h += min(20.0, forensics.architectural_turn_count * 6.0)
            h_val = round(min(96.0, base_h + c_hits * 24.0 + d_hits * 7.0), 1)
            s_val = round(min(98.0, max(h_val, base_h + (c_hits + d_hits) * 24.0)), 1)
            radar_honest.append(h_val)
            radar_surface.append(s_val)

        target_jd_raw = next((j for j in jobs if j["job_id"] == effective_item.job_id), jobs[0])
        radar_target = [float(x) for x in target_jd_raw.get("radar_target", [75, 75, 75, 70, 60, 70])]

        if render_charts:
            bar_path, radar_path = generate_job_match_charts(
                prefix=chart_prefix,
                output_dir=get_charts_dir(),
                role_matches=role_matches,
                radar_dimensions=RADAR_DIMENSIONS,
                radar_honest=radar_honest,
                radar_surface=radar_surface,
                radar_target=radar_target,
                target_title=effective_item.job_title,
            )
        else:
            bar_path, radar_path = "", ""

        ev_job = EvidenceRecord(
            evidence_id=self._next_ev_id("JOB"),
            source_type=EvidenceType.TOOL_OUTPUT,
            source_ref=f"tool:job_matcher:{effective_item.job_id}",
            summary=(
                f"岗位匹配与可视化工具核验：推荐主攻「{effective_item.job_title}」"
                f"（实证匹配度 {effective_item.honest_match_score}% / 表面匹配度 {effective_item.surface_match_score}%，"
                f"泡沫差 {effective_item.inflation_gap}%）；图表已导出至 `{Path(bar_path).name}` 与 `{Path(radar_path).name}`。"
            ),
            raw_payload={
                "requested_target_role": requested_key,
                "effective_recommended_role": effective_item.role_key,
                "effective_recommended_title": effective_item.job_title,
                "honest_match_score": effective_item.honest_match_score,
                "surface_match_score": effective_item.surface_match_score,
                "pivot_recommended": pivot_recommended,
                "bar_chart_path": bar_path,
                "radar_chart_path": radar_path,
            },
            created_step=step_id,
        )

        return {
            "requested_target_role": requested_key,
            "effective_recommended_role": effective_item.role_key,
            "effective_recommended_title": effective_item.job_title,
            "pivot_recommended": pivot_recommended,
            "pivot_reason": pivot_reason,
            "parsed_custom_jd": parsed_custom_jd,
            "catalog_total_evaluated": len(jobs),
            "role_matches": role_matches,
            "radar_dimensions": RADAR_DIMENSIONS,
            "radar_honest_scores": radar_honest,
            "radar_surface_scores": radar_surface,
            "radar_target_scores": radar_target,
            "bar_chart_path": bar_path,
            "radar_chart_path": radar_path,
            "evidence_ids": [ev_job.evidence_id],
        }, [ev_job]

    # ==================== Tool 3: Deterministic Capability Gap & Time-Boxed Micro-Experiment Planner ====================

    def plan_capability_completion(
        self,
        forensics: ProjectForensicsArtifact,
        target_role_key: str,
        constraints: CareerConstraints,
        step_id: int = 3,
    ) -> tuple[dict[str, Any], list[EvidenceRecord]]:
        """Build deterministic time-boxed micro-experiments and interview grill questions."""
        self.tool_calls_count += 1
        exp_bank = self.load_experiment_bank()
        jobs, _ = self.resolve_effective_jobs(constraints)
        target_jd = next((j for j in jobs if j["role_key"] == target_role_key), jobs[0])
        track_jds = [j for j in jobs if j["role_key"] == target_role_key] or [target_jd]

        available_hours = constraints.available_prep_hours
        sprint_mode = constraints.prep_days <= 2 or available_hours <= 5.0
        schedule_mode = "SPRINT_TRIAGE" if sprint_mode else "DEEP_MASTERY"

        all_track_must: list[str] = []
        all_track_bonus: list[str] = []
        for tj in track_jds:
            for ms in tj.get("must_have_skills", []):
                if ms not in all_track_must:
                    all_track_must.append(ms)
            for bs in tj.get("bonus_skills", []):
                if bs not in all_track_bonus and bs not in all_track_must:
                    all_track_bonus.append(bs)

        track_foundation_map: dict[str, list[str]] = {
            "ai_agent_engineer": [
                "LLM Prompt & Structured Output",
                "Pydantic / Schema Validation",
                "HTTPX / REST API Client",
                "Multi-Agent Orchestration",
                "Evidence Ledger / DAG Traceability",
                "RAG / Vector Retrieval",
                "SQLite / SQL Database",
                "Asyncio / Concurrency",
                "Unit Testing & Verification",
                "AST / Static Code Analysis",
                "Linux / WSL & Git Workflow",
                "Docker / Kubernetes Microservices",
            ],
            "python_backend": [
                "HTTP Server / Web Backend",
                "SQLite / SQL Database",
                "Asyncio / Concurrency",
                "Pydantic / Schema Validation",
                "HTTPX / REST API Client",
                "Redis / Distributed Cache",
                "Kafka / Message Queue",
                "Docker / Kubernetes Microservices",
                "Unit Testing & Verification",
                "Linux / WSL & Git Workflow",
                "CLI Tooling (Typer/Argparse)",
                "C/C++ Systems & Profiling",
            ],
            "data_engineer": [
                "Pandas / NumPy Data Processing",
                "SQLite / SQL Database",
                "Matplotlib / Data Visualization",
                "Scikit-Learn / Classical ML",
                "Asyncio / Concurrency",
                "HTTPX / REST API Client",
                "Pydantic / Schema Validation",
                "Kafka / Message Queue",
                "Unit Testing & Verification",
                "Linux / WSL & Git Workflow",
                "Docker / Kubernetes Microservices",
            ],
            "llm_algorithm": [
                "PyTorch / Model Fine-tuning",
                "Scikit-Learn / Classical ML",
                "RAG / Vector Retrieval",
                "Pandas / NumPy Data Processing",
                "LLM Prompt & Structured Output",
                "C/C++ Systems & Profiling",
                "Linux / WSL & Git Workflow",
                "Unit Testing & Verification",
                "Matplotlib / Data Visualization",
                "Docker / Kubernetes Microservices",
            ],
            "fullstack_web": [
                "HTML/CSS/JS Interactive UI",
                "React / Vue Frontend",
                "HTTP Server / Web Backend",
                "SQLite / SQL Database",
                "HTTPX / REST API Client",
                "Pydantic / Schema Validation",
                "Asyncio / Concurrency",
                "Matplotlib / Data Visualization",
                "Unit Testing & Verification",
                "Docker / Kubernetes Microservices",
                "Linux / WSL & Git Workflow",
            ],
            "qa_dev": [
                "Unit Testing & Verification",
                "AST / Static Code Analysis",
                "HTTPX / REST API Client",
                "HTTP Server / Web Backend",
                "SQLite / SQL Database",
                "Asyncio / Concurrency",
                "CLI Tooling (Typer/Argparse)",
                "Linux / WSL & Git Workflow",
                "Docker / Kubernetes Microservices",
                "Pydantic / Schema Validation",
            ],
        }
        foundation_pillars = track_foundation_map.get(
            target_role_key,
            track_foundation_map["ai_agent_engineer"],
        )

        jd_priority_skills = all_track_must + all_track_bonus

        # Order skills needing completion across 4 comprehensive tiers:
        # 1) AI_DELEGATED skills in repo matching target track JDs
        # 2) Other AI_DELEGATED skills in repo (including skills stripped of pasted-prompt inflation)
        # 3) Missing must-have skills across target track JDs
        # 4) Bonus & foundational CS / engineering / production skills for the track
        ordered_candidates: list[tuple[str, OwnershipLevel, str, str]] = []
        seen_s: set[str] = set()

        for s in forensics.ai_delegated_techs:
            if constraints.exclude_frontend_emphasis and get_tech_category(s) == "frontend":
                continue
            if s in jd_priority_skills and s not in seen_s:
                seen_s.add(s)
                ordered_candidates.append((s, OwnershipLevel.AI_DELEGATED, "P0_MUST_DO", "项目内AI代劳盲区"))

        for s in forensics.ai_delegated_techs:
            if constraints.exclude_frontend_emphasis and get_tech_category(s) == "frontend":
                continue
            if s not in seen_s:
                seen_s.add(s)
                ordered_candidates.append((s, OwnershipLevel.AI_DELEGATED, "P0_MUST_DO", "项目内AI代劳盲区"))

        for s in all_track_must:
            if constraints.exclude_frontend_emphasis and get_tech_category(s) == "frontend":
                continue
            if s not in forensics.verified_core_techs and s not in seen_s:
                seen_s.add(s)
                ordered_candidates.append((s, OwnershipLevel.UNSUPPORTED, "P0_MUST_DO", "目标岗位必会缺口"))

        for s in all_track_bonus + foundation_pillars:
            if constraints.exclude_frontend_emphasis and get_tech_category(s) == "frontend":
                continue
            if s not in forensics.verified_core_techs and s not in seen_s:
                seen_s.add(s)
                ordered_candidates.append((s, OwnershipLevel.UNSUPPORTED, "P1_RECOMMENDED", "赛道进阶与工程底座"))

        # Build interview grill items (top gaps + 1 deep architecture defense check on VERIFIED_CORE)
        grill_items: list[InterviewGrillItem] = []
        q_seq = 0
        for skill, lvl, _prio, gap_cat in ordered_candidates[:6]:
            tpl = exp_bank.get(skill, exp_bank.get("__DEFAULT__", {}))
            q_seq += 1
            risk_txt = (
                f"`{skill}` 在当前项目中属于 AI 代写/转贴盲区，缺乏本人手调与排错实证，被追问底层细节极易露馅。"
                if lvl == OwnershipLevel.AI_DELEGATED
                else f"`{skill}` 属于「{gap_cat}」，是目标赛道「{target_jd['job_title']}」常见考察点，当前项目尚未实证覆盖。"
            )
            grill_items.append(
                InterviewGrillItem(
                    question_id=f"Q-{q_seq:02d}",
                    target_skill=skill,
                    ownership_level=lvl,
                    interviewer_question=tpl.get(
                        "grill_question",
                        f"请结合你项目里的具体代码，讲讲 `{skill}` 的核心实现机制；如果线上报错或数据量翻十倍你会改哪几行？",
                    ),
                    why_high_risk=risk_txt,
                    honest_answer_framework=tpl.get(
                        "safe_boundary",
                        "坦诚说明借助 AI 完成了样板搭建，重点展示自己对该模块输入输出契约、边界异常及复盘微实验的掌握。",
                    ),
                    evidence_ids=list(forensics.evidence_ids[:2]),
                )
            )

        if forensics.verified_core_techs:
            core_s = forensics.verified_core_techs[0]
            tpl = exp_bank.get(core_s, {})
            q_seq += 1
            grill_items.append(
                InterviewGrillItem(
                    question_id=f"Q-{q_seq:02d}",
                    target_skill=core_s,
                    ownership_level=OwnershipLevel.VERIFIED_CORE,
                    interviewer_question=tpl.get(
                        "grill_question",
                        f"你在 `{core_s}` 模块为什么这样选型？相比其它主流方案做了什么工程权衡？",
                    ),
                    why_high_risk="属于你真实主导的核心亮点，面试官必深挖设计取舍以确认非背诵八股。",
                    honest_answer_framework="直接结合你在开发时的真实约束决策（如环境兼容性、零依赖、确定性校验）展开 STAR 讲述。",
                    evidence_ids=list(forensics.evidence_ids[:2]),
                )
            )

        # Deterministically pack micro-experiments within `available_hours` budget, while keeping ALL remaining gaps in `backlog_experiments`!
        selected_exps: list[MicroExperimentItem] = []
        backlog_exps: list[MicroExperimentItem] = []
        deferred_topics: list[str] = []
        accumulated_hours = 0.0
        all_seq = 0

        for skill, lvl, prio, gap_cat in ordered_candidates:
            tpl = exp_bank.get(skill) or exp_bank.get("__DEFAULT__", {})
            if not tpl:
                continue
            full_h = float(tpl.get("estimated_hours", 2.0))
            est_h = round(min(full_h, 1.5), 1) if sprint_mode else round(full_h, 1)
            all_seq += 1
            title_prefix = "【急面突击走读】" if sprint_mode else "【动手微实验】"
            steps = list(tpl.get("sprint_steps" if sprint_mode and tpl.get("sprint_steps") else "experiment_steps", []))
            risk_txt = (
                f"`{skill}` 在当前项目中属于 AI 代写/转贴盲区，日志缺乏本人架构与排错介入记录，面试深挖极易穿帮。"
                if lvl == OwnershipLevel.AI_DELEGATED
                else f"`{skill}` 属于{gap_cat}，是目标岗位高频技术考点，需通过动手微实验建立实证理解。"
            )
            grill_q = tpl.get(
                "grill_question",
                f"请结合具体代码场景，解释 `{skill}` 的底层工作机制与异常边界处理方式。",
            )
            safe_b = tpl.get(
                "safe_boundary",
                "实事求是说明个人主导与 AI 辅助边界，聚焦展示通过微实验亲手验证的核心机制与测试结论。",
            )

            fits_budget = round(accumulated_hours + est_h, 1) <= available_hours
            exp_obj = MicroExperimentItem(
                exp_id=f"EXP-{all_seq:02d}",
                target_skill=skill,
                title=f"{title_prefix}{tpl['title']}",
                gap_category=gap_cat,
                scheduled_in_budget=fits_budget,
                knowledge_to_study=list(tpl.get("knowledge_points", [])),
                experiment_steps=steps,
                verification_criterion=tpl.get("verification_criterion", "能够脱离 AI 独立复述核心数据流并通过断点/单测验证。"),
                estimated_hours=est_h,
                priority="P0_MUST_DO" if prio == "P0_MUST_DO" else "P1_RECOMMENDED",
                unlocks_resume_phrasing=tpl.get("unlocks_resume_phrasing", f"掌握 {skill} 核心机制并完成边界验证实验"),
                grill_question=grill_q,
                why_high_risk=risk_txt,
                safe_boundary=safe_b,
            )

            if fits_budget:
                accumulated_hours = round(accumulated_hours + est_h, 1)
                selected_exps.append(exp_obj)
            else:
                backlog_exps.append(exp_obj)
                deferred_topics.append(f"{skill}（{gap_cat} · 需 {est_h}h，超出当前 {available_hours}h 预算，可在方块矩阵中随时点开选学）")

        ev_plan = EvidenceRecord(
            evidence_id=self._next_ev_id("PLAN"),
            source_type=EvidenceType.TOOL_OUTPUT,
            source_ref=f"tool:coach_planner:{target_role_key}:{schedule_mode}",
            summary=(
                f"能力补全精算工具（模式 `{schedule_mode}`，预算 {available_hours}h）："
                f"共检出待补全技能 {len(selected_exps) + len(backlog_exps)} 项，本期排入 {len(selected_exps)} 项微实验"
                f"（精确总耗时 {accumulated_hours}h <= {available_hours}h），备选进阶库 {len(backlog_exps)} 项。"
            ),
            raw_payload={
                "target_role": target_role_key,
                "schedule_mode": schedule_mode,
                "available_hours": available_hours,
                "total_planned_hours": accumulated_hours,
                "experiment_ids": [e.exp_id for e in selected_exps],
                "backlog_count": len(backlog_exps),
                "deferred_topics": deferred_topics,
            },
            created_step=step_id,
        )

        return {
            "target_role": target_role_key,
            "prep_days": constraints.prep_days,
            "available_hours": available_hours,
            "total_planned_hours": accumulated_hours,
            "schedule_mode": schedule_mode,
            "high_risk_questions": grill_items,
            "micro_experiments": selected_exps,
            "backlog_experiments": backlog_exps,
            "deferred_topics": deferred_topics,
            "evidence_ids": [ev_plan.evidence_id],
        }, [ev_plan]

    # ==================== Tool 4: Anti-Fabrication Resume Auditor & 3-Format Exporter ====================

    def audit_and_export_resume(
        self,
        export_prefix: str,
        forensics: ProjectForensicsArtifact,
        constraints: CareerConstraints,
        target_role: str,
        target_job_title: str,
        project_header: str,
        role_title_in_project: str,
        tech_stack_line: str,
        skills_summary_lines: list[str],
        honest_now_bullets: list[ResumeBulletItem],
        unlock_after_plan_bullets: list[ResumeBulletItem],
        interview_redlines: list[str],
        valid_exp_ids: list[str] | None = None,
        additional_projects: list[ProjectExperienceSection] | None = None,
        step_id: int = 4,
    ) -> tuple[dict[str, Any], list[EvidenceRecord]]:
        """Run 6 deterministic honesty/compliance checks and export HTML + DOCX + PDF resumes."""
        self.tool_calls_count += 1
        checks: list[ResumeAuditCheck] = []
        violation_codes: list[str] = []
        extra_projs = list(additional_projects or [])
        extra_texts = [
            f"{ep.project_header} {ep.tech_stack_line} " + " ".join(b.text for b in ep.bullets)
            for ep in extra_projs
        ]

        in_repo_techs = set(forensics.verified_core_techs) | set(forensics.ai_delegated_techs)
        honest_corpus = " \n ".join(
            [project_header, role_title_in_project, tech_stack_line]
            + skills_summary_lines
            + [b.text for b in honest_now_bullets]
            + extra_texts
        )
        honest_lower = honest_corpus.lower()

        # Check 1: Zero fabricated / unsupported technologies or fake high-QPS claims
        fabricated_found: list[str] = []
        for canonical_key, label, patterns in FABRICATION_BUZZWORDS:
            if canonical_key != "__HIGH_QPS_BOAST__" and canonical_key in in_repo_techs:
                continue
            if any(re.search(pat, honest_lower) for pat in patterns):
                fabricated_found.append(label)

        for unsup in forensics.unsupported_techs:
            # Check explicit unsupported canonical name tokens
            short_tok = unsup.split("/")[0].strip().lower()
            if len(short_tok) >= 3 and short_tok in honest_lower and unsup not in in_repo_techs:
                if unsup not in fabricated_found:
                    fabricated_found.append(unsup)

        c1_pass = len(fabricated_found) == 0
        if not c1_pass:
            violation_codes.append("FABRICATED_TECH_OR_METRIC")
        checks.append(
            ResumeAuditCheck(
                check_name="反无据技术与虚构指标门禁 (No Fabricated Tech/QPS)",
                passed=c1_pass,
                violation_code=None if c1_pass else "FABRICATED_TECH_OR_METRIC",
                detail="通过：简历未出现任何代码库缺失技术或虚构高并发指标。" if c1_pass else f"违规：检出无代码依据的夸大词：{', '.join(fabricated_found)}",
                evidence_ids=list(forensics.evidence_ids[:2]),
            )
        )

        # Check 2: No overclaiming AI-delegated modules as 100% hand-written core
        overclaimed_items: list[str] = []
        for b in honest_now_bullets:
            bl = b.text.lower()
            has_overclaim_phrase = any(re.search(pat, bl) for pat in OVERCLAIM_PATTERNS)
            mentioned_in_b = detect_mentioned_techs(b.text)
            delegated_in_b = [t for t in mentioned_in_b if t in forensics.ai_delegated_techs]
            if has_overclaim_phrase and (delegated_in_b or b.ownership_level == OwnershipLevel.AI_DELEGATED):
                overclaimed_items.append(f"{b.bullet_id}({','.join(delegated_in_b) or 'AI代写模块'})")

        c2_pass = len(overclaimed_items) == 0
        if not c2_pass:
            violation_codes.append("OVERCLAIMED_AI_DELEGATION")
        checks.append(
            ResumeAuditCheck(
                check_name="AI代劳模块诚实边界门禁 (No Overclaimed AI Delegation)",
                passed=c2_pass,
                violation_code=None if c2_pass else "OVERCLAIMED_AI_DELEGATION",
                detail="通过：当前可投递条目未将 AI 代写盲区包装为独立从零手写。" if c2_pass else f"违规：将 AI 代劳模块过度包装为纯手写：{', '.join(overclaimed_items)}",
                evidence_ids=list(forensics.evidence_ids[:2]),
            )
        )

        # Check 3: Every honest_now bullet anchored to valid evidence IDs
        unanchored = [b.bullet_id for b in honest_now_bullets if not b.evidence_ids]
        c3_pass = len(honest_now_bullets) >= 2 and len(unanchored) == 0
        if not c3_pass:
            violation_codes.append("MISSING_EVIDENCE_ANCHOR")
        checks.append(
            ResumeAuditCheck(
                check_name="简历条目逐项证据绑定 (Bullet Evidence Anchoring)",
                passed=c3_pass,
                violation_code=None if c3_pass else "MISSING_EVIDENCE_ANCHOR",
                detail=f"通过：全部 {len(honest_now_bullets)} 条核心经历均绑定取证编号。" if c3_pass else f"违规：存在未绑定证据或条目不足：{unanchored}",
                evidence_ids=list(forensics.evidence_ids[:2]),
            )
        )

        # Check 4: User constraint alignment (e.g., exclude_frontend_emphasis or senior proof boundary)
        c4_pass = True
        c4_detail = "通过：符合当前目标岗位聚焦与用户排除项约束。"
        c4_code = None
        if constraints.exclude_frontend_emphasis:
            fe_bullets = [
                b.bullet_id
                for b in honest_now_bullets
                if b.focus_area == "frontend" or any(k in b.text.lower() for k in ("主导前端炫酷界面", "主攻前端视觉组件", "react组件库架构"))
            ]
            if fe_bullets:
                c4_pass = False
                c4_code = "VIOLATED_FRONTEND_EXCLUSION"
                c4_detail = f"违规：用户已要求弱化/剔除前端偏重描述，但条目 {fe_bullets} 仍以纯前端为主。"
                violation_codes.append(c4_code)

        if constraints.require_senior_production_proof and (
            forensics.total_code_lines < 80 or forensics.overall_ownership_score < 40.0
        ):
            c4_pass = False
            c4_code = "INSUFFICIENT_SUBSTANCE_FOR_SENIOR_ROLE"
            c4_detail = (
                f"硬性失配：当前项目仅 {forensics.total_code_lines} 行且实证掌控度 {forensics.overall_ownership_score}%，"
                "无法诚实支撑高级分布式架构师生产级履历要求。"
            )
            violation_codes.append(c4_code)

        checks.append(
            ResumeAuditCheck(
                check_name="求职条件与岗位聚焦一致性 (Constraint & Focus Alignment)",
                passed=c4_pass,
                violation_code=c4_code,
                detail=c4_detail,
                evidence_ids=list(forensics.evidence_ids[:1]),
            )
        )

        # Check 5: Unlock bullets properly linked to micro-experiments
        exp_set = set(valid_exp_ids or [])
        bad_unlocks = [
            b.bullet_id
            for b in unlock_after_plan_bullets
            if not b.required_exp_id or (exp_set and b.required_exp_id not in exp_set)
        ]
        c5_pass = len(bad_unlocks) == 0
        if not c5_pass:
            violation_codes.append("INVALID_EXPERIMENT_UNLOCK_LINK")
        checks.append(
            ResumeAuditCheck(
                check_name="进阶解锁条目绑定微实验 (Micro-Experiment Unlock Binding)",
                passed=c5_pass,
                violation_code=None if c5_pass else "INVALID_EXPERIMENT_UNLOCK_LINK",
                detail="通过：进阶储备条目均正确关联补全微实验编号。" if c5_pass else f"违规：解锁条目未关联有效微实验：{bad_unlocks}",
                evidence_ids=list(forensics.evidence_ids[:1]),
            )
        )

        # Export 3 aesthetic resume files (HTML, DOCX, PDF)
        exported_files = export_resume_all_formats(
            prefix=export_prefix,
            export_dir=get_exports_dir(),
            candidate_name=constraints.candidate_name,
            education=constraints.education,
            target_job_title=target_job_title,
            target_city=constraints.target_city,
            project_header=project_header,
            role_title_in_project=role_title_in_project,
            tech_stack_line=tech_stack_line,
            skills_summary_lines=skills_summary_lines,
            honest_now_bullets=honest_now_bullets,
            unlock_after_plan_bullets=unlock_after_plan_bullets,
            interview_redlines=interview_redlines,
            additional_projects=extra_projs,
        )

        files_ok = all(Path(p).exists() and Path(p).stat().st_size > 200 for p in exported_files.values())
        if not files_ok:
            violation_codes.append("EXPORT_FILE_FAILED")
        checks.append(
            ResumeAuditCheck(
                check_name="多格式美观简历产物生成 (HTML / DOCX / PDF Export)",
                passed=files_ok,
                violation_code=None if files_ok else "EXPORT_FILE_FAILED",
                detail=(
                    f"通过：已生成 HTML ({Path(exported_files['html']).stat().st_size}B)、"
                    f"DOCX ({Path(exported_files['docx']).stat().st_size}B)、"
                    f"PDF ({Path(exported_files['pdf']).stat().st_size}B)。"
                    if files_ok
                    else "失败：部分简历导出文件为空或未生成。"
                ),
                evidence_ids=[],
            )
        )

        overall_passed = len(violation_codes) == 0
        ev_res = EvidenceRecord(
            evidence_id=self._next_ev_id("RES"),
            source_type=EvidenceType.TOOL_OUTPUT,
            source_ref=f"tool:resume_auditor_exporter:{export_prefix}",
            summary=(
                f"简历合规审计与排版导出：{'全部 6 项通过' if overall_passed else '检出违规 ' + ','.join(violation_codes)}；"
                f"已导出 HTML/DOCX/PDF 三格式简历文件。"
            ),
            raw_payload={
                "honesty_audit_passed": overall_passed,
                "violation_codes": violation_codes,
                "exported_files": exported_files,
            },
            created_step=step_id,
        )

        return {
            "honesty_audit_passed": overall_passed,
            "audit_checks": checks,
            "violation_codes": violation_codes,
            "exported_files": exported_files,
            "evidence_ids": [ev_res.evidence_id],
        }, [ev_res]
