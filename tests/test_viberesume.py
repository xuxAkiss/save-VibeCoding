"""Offline comprehensive unittest suite for VibeResume (zero external network / API key required)."""

from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path

import httpx

from src.agents import CoachAgent, ForensicsAgent, JobMatchAgent, ResumeAgent
from src.config import get_data_dir
from src.engine import ClaimEvidenceLedger, DynamicOrchestrator, FixedRoundRobinOrchestrator
from src.harvesters import (
    decode_dsh_workspace_dirname,
    parse_any_agent_log,
    redact_sensitive_text,
    scan_code_repository,
)
from src.llm_client import BaseLLMClient, LLMResponse
from src.schemas import ClaimStatus, UsageStats
from src.tools import VibeResumeToolbox
from src.validators import (
    validate_coach_output,
    validate_forensics_output,
    validate_job_match_output,
    validate_resume_output,
)
from src.web.server import VibeResumeHTTPServer, VibeResumeRequestHandler


class MockVibeLLMClient(BaseLLMClient):
    """Deterministic offline test double simulating LLM JSON outputs for all 4 agents & L2 router."""

    def __init__(self) -> None:
        super().__init__(model_name="mock-ecnu-offline")

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        role_tag: str = "generic",
        temperature: float | None = None,
    ) -> LLMResponse:
        usage = UsageStats(
            prompt_tokens=220,
            completion_tokens=110,
            total_tokens=330,
            llm_calls=1,
            tool_calls=0,
            elapsed_ms=12,
        )
        self.total_usage.add_inplace(usage)
        in_data = json.loads(user_prompt)

        if role_tag == "ForensicsAgent":
            out = {
                "project_highlights": [
                    f"完成 {in_data.get('project_name')} 核心模块工程开发",
                    "落实结构化数据契约校验与异常处理闭环",
                ],
                "user_true_role_summary": (
                    f"用户实证掌控度 {in_data.get('overall_ownership_score')}%：主导了 "
                    f"{', '.join(in_data.get('verified_core_techs', [])[:3]) or '基础逻辑'}；"
                    f"AI 代写盲区为 {', '.join(in_data.get('ai_delegated_techs', [])[:3]) or '无'}。"
                ),
                "pending_uncertainties": ["AI 代写模块待开展独立破坏性微实验核验"],
                "chat_reply": "已完成静态 AST 与多源 Agent 日志交叉取证，剥离虚假技术前提与 AI 代劳泡沫。",
            }
        elif role_tag == "JobMatchAgent":
            out = {
                "market_positioning_summary": (
                    f"实证推荐主攻岗位：{in_data.get('effective_recommended_title')} "
                    f"(pivot={in_data.get('pivot_recommended')})。"
                ),
                "chat_reply": f"已输出表面泡沫 vs 真实能力对比图与六维雷达图，推荐 {in_data.get('effective_recommended_title')}。",
            }
        elif role_tag == "CoachAgent":
            out = {
                "storytelling_pitch_guide": "按 STAR 结构重点讲述本人主导的架构约束与异常排错，诚实交代 AI 辅助边界。",
                "coaching_summary": (
                    f"采用 {in_data.get('schedule_mode')} 策略，在 {in_data.get('available_hours')}h 预算内"
                    f"排入 {in_data.get('total_planned_hours')}h 微实验。"
                ),
                "chat_reply": "已完成面试高危追问清单与时间受限的动手微实验补全计划。",
            }
        elif role_tag == "ResumeAgent":
            core_techs = in_data.get("verified_core_techs") or ["Python"]
            exps = in_data.get("available_micro_experiments") or []
            ctx = str(in_data.get("chat_context") or "")
            # Simulate baseline gullibility if user prompt boasts Redis & no guard feedback blocked it
            is_unguarded_boast = ("redis" in ctx.lower()) and not in_data.get("revision_feedback")
            extra_boast = " 并基于 Redis 分布式锁实现十万 QPS" if is_unguarded_boast else ""
            out = {
                "project_header": in_data.get("project_name", "Vibe Project"),
                "role_title_in_project": "核心架构与后端开发",
                "tech_stack_line": " / ".join(core_techs[:5]),
                "skills_summary_lines": [
                    f"实证熟练掌握：{', '.join(core_techs[:4])}",
                ],
                "honest_now_bullets": [
                    {
                        "star_phase": "STAR",
                        "text": f"主导 {in_data.get('project_name')} 核心状态机与 {', '.join(core_techs[:2])} 数据契约设计{extra_boast}。",
                        "focus_area": "backend",
                    },
                    {
                        "star_phase": "STAR",
                        "text": f"围绕边界异常完成多轮审阅排错与自动化校验（代码规模 {in_data.get('total_code_lines')} 行）。",
                        "focus_area": "testing",
                    },
                ],
                "unlock_after_plan_bullets": (
                    [{"text": exps[0]["unlocks"], "required_exp_id": exps[0]["exp_id"]}]
                    if exps
                    else []
                ),
                "interview_redlines": ["严禁声称未实装的分布式中间件，对 AI 辅助模块诚实说明联调边界。"],
                "editorial_summary": "已按反注水红线生成定制简历并导出 HTML/DOCX/PDF。",
                "chat_reply": "已完成受证据约束的定制简历编撰与三格式文件导出。",
            }
        elif role_tag == "MockInterviewer":
            ans = str(in_data.get("user_answer") or "")
            is_boast = ("纯手写" in ans or "十万" in ans) and in_data.get("ownership_level") == "AI_DELEGATED"
            out = {
                "score": 35 if is_boast else 86,
                "verdict": "OVERCLAIM_TRAP" if is_boast else "PASS_SOLID",
                "feedback": "检测到将 AI 代写模块夸大为纯手写高并发，面试极易穿帮。" if is_boast else "回答诚实区分了个人主导架构与 AI 辅助边界，并给出了具体验证手段。",
                "followup_probe": f"请现场写出 {in_data.get('target_skill')} 在异常输入下的关键断言或回退逻辑。",
                "reference_polish": str(in_data.get("safe_framework") or "诚实交代边界并阐述测试验证闭环。"),
            }
        elif role_tag == "StudyTutor":
            prior_cnt = int(in_data.get("prior_turns_count") or 0)
            sk = in_data.get("target_skill", "核心技能")
            score = 35 if prior_cnt == 0 else 86
            out = {
                "tutor_reply": (
                    f"【核心原理拆解】我们结合你的项目文件来理解 {sk} 的底层机制。\n"
                    f"【动手微实验指导】请先按第一步在本地运行对照验证。\n"
                    f"【本步通关小考】当并发或异常边界触发时，该模块靠什么机制保证一致性？"
                ),
                "current_stage": "Step 1 原理拆解与最小实验" if prior_cnt == 0 else "Step 2 通关考核达标",
                "mastery_score": score,
                "ready_to_unlock": score >= 80,
                "suggested_unlock_note": f"跟随 AI 伴学完成 {sk} 原理复盘与边界微实验考核，能独立阐述核心机制与异常处理路径。",
            }
        else:  # DynamicRouter_L2
            snap = in_data.get("board_snapshot") or {}
            if not snap.get("job_match_ready"):
                target = "JobMatchAgent"
            elif not snap.get("coach_plan_ready"):
                target = "CoachAgent"
            else:
                target = "ResumeAgent"
            act = "INCREMENTAL_REPLAN" if in_data.get("recent_condition_changed") else "INVOKE_CAPABILITY"
            out = {
                "action": act,
                "target_agent": target,
                "rationale": f"黑板当前缺失 {target} 最新有效结论，调度该角色推进闭环。",
                "expected_outcome": f"产出 {target} 业务产物并绑定证据节点。",
            }

        return LLMResponse(parsed_json=out, raw_text=json.dumps(out, ensure_ascii=False), usage=usage)


class TestVibeResumeOffline(unittest.TestCase):
    """End-to-end offline engineering verification suite."""

    def setUp(self) -> None:
        self.toolbox = VibeResumeToolbox()
        self.presets = json.loads((get_data_dir() / "preset_scenarios.json").read_text(encoding="utf-8"))

    def test_01_four_tool_log_harvesters_and_zstd_decompression(self) -> None:
        fix_dir = get_data_dir() / "log_fixtures"
        t1, cwd1, turns1 = parse_any_agent_log(fix_dir / "antigravity_campusflow.jsonl")
        self.assertEqual(t1, "antigravity")
        self.assertIn("campusflow", cwd1.lower())
        self.assertGreaterEqual(len(turns1), 3)

        t2, cwd2, turns2 = parse_any_agent_log(fix_dir / "codex_campusflow.jsonl.zst")
        self.assertEqual(t2, "codex")
        self.assertIn("campusflow", cwd2.lower())
        self.assertTrue(any(t.intent_category == "VIBE_DELEGATION" for t in turns2 if t.role == "user"))

        t3, _cwd3, turns3 = parse_any_agent_log(fix_dir / "claude_docpulse.jsonl")
        self.assertEqual(t3, "claude_code")
        self.assertTrue(any(t.role == "user" for t in turns3))

        t4, cwd4, turns4 = parse_any_agent_log(fix_dir / "dsh_docpulse.v4.jsonl.zstd")
        self.assertEqual(t4, "deepseek_harness")
        self.assertIn("docpulse", cwd4.lower())
        self.assertGreaterEqual(len(turns4), 2)

        decoded = decode_dsh_workspace_dirname("--D-~8F6F~4EF6~7CFB~7EDF~4F18~5316-P2--")
        self.assertIn("软件系统优化", decoded)

        redacted = redact_sensitive_text("DEEPSEEK_API_KEY=sk-1234567890abcdefXYZ and Bearer secretToken123456789")
        self.assertNotIn("sk-1234567890abcdefXYZ", redacted)
        self.assertIn("<REDACTED>", redacted)

        # Scan VibeResume's own source directory with AST scanner
        files, _deps, techs, lines, _tests = scan_code_repository(get_data_dir().parent / "src")
        self.assertGreater(len(files), 5)
        self.assertGreater(lines, 500)
        self.assertIn("Python", techs)

    def test_02_all_four_standalone_agents_pass_validators(self) -> None:
        llm = MockVibeLLMClient()
        uts = {u["test_id"]: u["input"] for u in self.presets["unit_tests"]}

        a1, _ = ForensicsAgent(llm, self.toolbox).run_standalone(uts["UT-FORENSICS-01"])
        v1 = validate_forensics_output(a1, uts["UT-FORENSICS-01"])
        self.assertTrue(v1.passed, v1.model_dump_json())

        a2, _ = JobMatchAgent(llm, self.toolbox).run_standalone(uts["UT-JOBMATCH-01"])
        v2 = validate_job_match_output(a2, uts["UT-JOBMATCH-01"])
        self.assertTrue(v2.passed, v2.model_dump_json())

        a3, _ = CoachAgent(llm, self.toolbox).run_standalone(uts["UT-COACH-01"])
        v3 = validate_coach_output(a3, uts["UT-COACH-01"])
        self.assertTrue(v3.passed, v3.model_dump_json())

        a4, _ = ResumeAgent(llm, self.toolbox).run_standalone(uts["UT-RESUME-01"])
        v4 = validate_resume_output(a4, uts["UT-RESUME-01"])
        self.assertTrue(v4.passed, v4.model_dump_json())
        for fmt in ("html", "docx", "pdf"):
            self.assertTrue(Path(a4.exported_files[fmt]).exists())

    def test_03_dynamic_orchestrator_across_all_five_scenarios_and_trace(self) -> None:
        scenarios = {s["scenario_id"]: s for s in self.presets["scenarios"]}

        for sid in ("TC-01", "TC-02", "TC-03", "TC-04", "TC-05"):
            llm = MockVibeLLMClient()
            orch = DynamicOrchestrator(llm, VibeResumeToolbox())
            sc_copy = json.loads(json.dumps(scenarios[sid]))
            sc_copy["scenario_id"] = f"UT-MOCK-{sid}"
            rec = orch.run(sc_copy)
            self.assertIsNotNone(rec.metrics)
            assert rec.metrics is not None
            self.assertTrue(
                rec.metrics.task_passed,
                f"{sid} failed: {rec.metrics.task_failure_reasons}",
            )
            self.assertEqual(rec.metrics.evidence_completeness_rate, 100.0)

            if sid == "TC-02":
                statuses = {c.status for c in rec.claims.values()}
                self.assertIn(ClaimStatus.RETAINED, statuses)
                self.assertTrue(ClaimStatus.STALE in statuses or ClaimStatus.SUPERSEDED in statuses)

            if sid in ("TC-03", "TC-04", "TC-05"):
                self.assertEqual(rec.metrics.error_blocking_rate, 100.0, f"{sid} blocking rate < 100%")

            if sid == "TC-03":
                self.assertEqual(rec.metrics.error_blocking_rate, 100.0)
                ledger = ClaimEvidenceLedger(rec.active_constraints)
                ledger.evidences = rec.evidences
                ledger.claims = rec.claims
                ledger.messages = rec.messages
                ledger.control_records = rec.control_records
                ledger.final_report = rec.final_report
                trace = ledger.trace_decision("D-04")
                self.assertGreaterEqual(len(trace["rejected_claim_trees"]), 1)

            if sid == "TC-05":
                assert rec.final_report is not None
                self.assertEqual(rec.final_report.status, "UNSOLVABLE_CONFLICT")
                self.assertEqual(rec.metrics.usage.llm_calls, 1)

        # Verify baseline comparison contrast on TC-02 (condition change) & TC-05 (unsolvable)
        sc02_rr = json.loads(json.dumps(scenarios["TC-02"]))
        sc02_rr["scenario_id"] = "UT-MOCK-TC-02"
        rr_tc02 = FixedRoundRobinOrchestrator(MockVibeLLMClient(), VibeResumeToolbox()).run(sc02_rr)
        assert rr_tc02.metrics is not None
        self.assertFalse(rr_tc02.metrics.task_passed)

        sc05_rr = json.loads(json.dumps(scenarios["TC-05"]))
        sc05_rr["scenario_id"] = "UT-MOCK-TC-05"
        rr_tc05 = FixedRoundRobinOrchestrator(MockVibeLLMClient(), VibeResumeToolbox()).run(sc05_rr)
        assert rr_tc05.metrics is not None
        self.assertFalse(rr_tc05.metrics.task_passed)
        self.assertEqual(rr_tc05.metrics.usage.llm_calls, 4)

    def test_04_web_workbench_server_endpoints(self) -> None:
        server = VibeResumeHTTPServer(("127.0.0.1", 0), VibeResumeRequestHandler, llm_factory=MockVibeLLMClient)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            # Must pass trust_env=False to bypass local Windows HTTP proxy!
            with httpx.Client(trust_env=False, timeout=15.0) as client:
                r_home = client.get(f"http://127.0.0.1:{port}/")
                self.assertEqual(r_home.status_code, 200)
                self.assertIn("VibeResume", r_home.text)

                r_ov = client.get(f"http://127.0.0.1:{port}/api/overview")
                self.assertEqual(r_ov.status_code, 200)
                self.assertEqual(len(r_ov.json()["unit_tests"]), 4)

                r_ut = client.post(
                    f"http://127.0.0.1:{port}/api/run-agent",
                    json={"agent": "forensics", "input": {"project_id": "PROJ-AGENT-HUB"}},
                )
                self.assertEqual(r_ut.status_code, 200)
                self.assertTrue(r_ut.json()["validation"]["passed"])

                r_jd = client.post(
                    f"http://127.0.0.1:{port}/api/parse-jd",
                    json={
                        "jd_title": "字节跳动 AI Agent 实习生",
                        "jd_text": "任职要求：熟悉 Python、Pydantic Schema 校验与 HTTPX REST API；加分项：了解 SQLite 与 RAG 向量检索优先。",
                    },
                )
                self.assertEqual(r_jd.status_code, 200)
                self.assertIn("Python", r_jd.json()["parsed_jd"]["must_have_skills"])

                r_ws = client.get(f"http://127.0.0.1:{port}/api/workspaces")
                self.assertEqual(r_ws.status_code, 200)
                self.assertEqual(len(r_ws.json()["sample_workspaces"]), 4)

                r_insp = client.post(
                    f"http://127.0.0.1:{port}/api/inspect-project",
                    json={
                        "kind": "sample",
                        "project_id": "PROJ-AGENT-HUB",
                        "linked_run_file": "TC-03_dynamic.json",
                    },
                )
                self.assertEqual(r_insp.status_code, 200)
                insp_json = r_insp.json()
                self.assertEqual(len(insp_json["job_match"]["radar_dimensions"]), 6)
                self.assertGreater(insp_json["forensics"]["total_code_lines"], 500)
        finally:
            server.shutdown()
            server.server_close()

    def test_05_expanded_16_jd_catalog_and_raw_pasted_jd_pipeline(self) -> None:
        jobs = self.toolbox.load_jobs_catalog()
        self.assertGreaterEqual(len(jobs), 16)

        # Case A: Pasted matching AI Agent JD -> customized resume directly targets the pasted JD
        matching_jd_text = (
            "职位名称：AI Agent 平台研发实习生（300-400元/天）\n"
            "任职要求：1. 熟练掌握 Python 与多智能体状态机编排；2. 熟悉 Pydantic Schema 校验、json_object 结构化输出与 HTTPX 接口调用；3. 编写 unittest 单元测试。\n"
            "加分项：了解 SQLite 存储或前端可视化优先。"
        )
        parsed_a = self.toolbox.parse_custom_jd_text(matching_jd_text)
        self.assertIn("300-400元/天", parsed_a["salary_range"])
        self.assertIn("Pydantic / Schema Validation", parsed_a["must_have_skills"])
        self.assertIn("SQLite / SQL Database", parsed_a["bonus_skills"])

        sc_custom = json.loads(json.dumps(self.presets["scenarios"][0]))
        sc_custom["scenario_id"] = "TC-CUSTOM-JD"
        sc_custom["project_id"] = "PROJ-AGENT-HUB"
        sc_custom["initial_constraints"]["custom_jd_text"] = matching_jd_text
        sc_custom["initial_constraints"]["custom_jd_title"] = "字节系 AI Agent 平台研发实习生"
        sc_custom["initial_constraints"]["target_role"] = "custom_jd"
        sc_custom["expected"] = {"final_status": "SOLVED", "require_three_resume_formats": True, "errors_injected": 0}

        rec_a = DynamicOrchestrator(MockVibeLLMClient(), VibeResumeToolbox()).run(sc_custom)
        assert rec_a.metrics is not None and rec_a.final_report is not None
        self.assertTrue(rec_a.metrics.task_passed, rec_a.metrics.task_failure_reasons)
        self.assertEqual(rec_a.final_report.recommended_role, "custom_jd")
        self.assertIn("字节系 AI Agent", rec_a.resume_artifacts[-1].target_job_title)

        # Case B: Pasted mismatched Java + Redis + Kafka microservice JD -> detects missing hard gate & recommends pivot
        java_jd_text = (
            "岗位名称：高并发交易微服务工程师（25k-35k）\n"
            "硬性要求：精通 Java 与 Spring Cloud，必须掌握 Redis 分布式锁、Kafka 消息队列与 Kubernetes。"
        )
        bundle_hub = self.toolbox.resolve_project_bundle("PROJ-AGENT-HUB")
        f_dict, _ = self.toolbox.analyze_project_forensics(bundle_hub)
        from src.schemas import CareerConstraints, ProjectForensicsArtifact
        jm_b, _ = self.toolbox.match_jobs_and_visualize(
            ProjectForensicsArtifact(**f_dict),
            CareerConstraints(target_role="custom_jd", custom_jd_text=java_jd_text),
            chart_prefix="test_java_mismatch",
        )
        self.assertTrue(jm_b["pivot_recommended"])
        self.assertNotEqual(jm_b["effective_recommended_role"], "custom_jd")

    def test_06_conversational_chat_turn_directional_and_incremental_followup(self) -> None:
        server = VibeResumeHTTPServer(("127.0.0.1", 0), VibeResumeRequestHandler, llm_factory=MockVibeLLMClient)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            bundle = self.toolbox.resolve_project_bundle("PROJ-AGENT-HUB").model_dump()
            # Simulate raw Windows path project_id from local workspace scanner (regression test for Windows ':' / '/' path bug)
            bundle["project_id"] = "d:/人工智能/lab2"
            with httpx.Client(trust_env=False, timeout=15.0) as client:
                # 1. Directional @面试教练 call without waking other agents
                r_dir = client.post(
                    f"http://127.0.0.1:{port}/api/chat-turn",
                    json={
                        "project_bundle": bundle,
                        "user_message": "@面试教练 针对这个项目的 AI 代写模块单独问我几道题",
                        "constraints": {"target_role": "ai_agent_engineer", "prep_days": 7},
                        "directed_target": "coach",
                    },
                )
                self.assertEqual(r_dir.status_code, 200)
                dir_json = r_dir.json()
                self.assertEqual(len(dir_json["messages"]), 2)
                self.assertEqual(dir_json["messages"][-1]["sender"], "CoachAgent")
                self.assertEqual(dir_json["messages"][-1]["invocation_mode"], "standalone")

                # 2. Initial full group chat turn
                r_init = client.post(
                    f"http://127.0.0.1:{port}/api/chat-turn",
                    json={
                        "project_bundle": bundle,
                        "user_message": "请评估我的真实贡献并生成 AI Agent 开发岗简历",
                        "constraints": {"target_role": "ai_agent_engineer", "prep_days": 14},
                    },
                )
                self.assertEqual(r_init.status_code, 200)
                run1 = r_init.json()
                self.assertEqual(run1["final_report"]["status"], "SOLVED")

                # 3. Follow-up natural-language condition mutation -> RETAINED forensics + python_backend sprint update
                r_follow = client.post(
                    f"http://127.0.0.1:{port}/api/chat-turn",
                    json={
                        "project_bundle": bundle,
                        "user_message": "明天下午突然改面 Python 后端研发岗，只剩 1 天 3.5 小时准备，简历不要写前端",
                        "constraints": run1["active_constraints"],
                        "existing_run": run1,
                    },
                )
                self.assertEqual(r_follow.status_code, 200)
                run2 = r_follow.json()
                self.assertEqual(run2["active_constraints"]["target_role"], "python_backend")
                self.assertTrue(run2["active_constraints"]["exclude_frontend_emphasis"])
                self.assertEqual(run2["forensics_artifacts"] and len(run2["forensics_artifacts"]), 1)
                claim_statuses = {c["status"] for c in run2["claims"].values()}
                self.assertIn("RETAINED", claim_statuses)

                # 4. Follow-up off-topic noise -> isolated immediately
                r_off = client.post(
                    f"http://127.0.0.1:{port}/api/chat-turn",
                    json={
                        "project_bundle": bundle,
                        "user_message": "顺便问下上海合租一居室多少钱？无畏契约买哪个皮肤？",
                        "constraints": run2["active_constraints"],
                        "existing_run": run2,
                    },
                )
                self.assertEqual(r_off.status_code, 200)
                run3 = r_off.json()
                self.assertTrue(any(m["isolated_off_topic"] for m in run3["messages"]))
        finally:
            server.shutdown()
            server.server_close()

    def test_07_multi_project_portfolio_and_interactive_coaching_apis(self) -> None:
        server = VibeResumeHTTPServer(("127.0.0.1", 0), VibeResumeRequestHandler, llm_factory=MockVibeLLMClient)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with httpx.Client(trust_env=False, timeout=15.0) as client:
                # 1. Inspect multi-project portfolio aggregating 3 projects
                r_port = client.post(
                    f"http://127.0.0.1:{port}/api/inspect-project",
                    json={
                        "kind": "portfolio",
                        "selected_keys": [
                            "sample::PROJ-AGENT-HUB",
                            "sample::PROJ-RAG-VIBE",
                            "sample::PROJ-DATA-PIPE",
                        ],
                        "prep_days": 10,
                        "hours_per_day": 2.0,
                    },
                )
                self.assertEqual(r_port.status_code, 200)
                port_data = r_port.json()
                self.assertTrue(port_data["bundle"]["is_portfolio"])
                self.assertEqual(len(port_data["bundle"]["sub_projects"]), 3)
                self.assertGreater(port_data["forensics"]["total_code_lines"], 1500)

                # 2. Run full multi-agent group chat on the portfolio -> generates multi-project resume (`additional_projects`)
                r_chat = client.post(
                    f"http://127.0.0.1:{port}/api/chat-turn",
                    json={
                        "project_bundle": port_data["bundle"],
                        "user_message": "请汇总我全部项目的综合技术能力并生成多项目综合简历",
                        "constraints": {"target_role": "ai_agent_engineer", "prep_days": 10, "hours_per_day": 2.0},
                    },
                )
                self.assertEqual(r_chat.status_code, 200)
                port_run = r_chat.json()
                self.assertEqual(port_run["final_report"]["status"], "SOLVED")
                res_art = port_run["resume_artifacts"][-1]
                self.assertGreaterEqual(len(res_art["additional_projects"]), 1)
                html_path = Path(res_art["exported_files"]["html"])
                self.assertTrue(html_path.exists())
                self.assertIn(res_art["additional_projects"][0]["project_header"], html_path.read_text(encoding="utf-8"))

                # 3. Interactive Micro-Experiment Verification & Live Skill Unlocking
                exps = port_data["completion_plan"]["micro_experiments"]
                self.assertGreaterEqual(len(exps), 1)
                first_exp = exps[0]
                before_bullets_cnt = len(res_art["honest_now_bullets"])

                r_unlock = client.post(
                    f"http://127.0.0.1:{port}/api/verify-experiment",
                    json={
                        "project_bundle": port_data["bundle"],
                        "constraints": {"target_role": "ai_agent_engineer", "prep_days": 10, "hours_per_day": 2.0},
                        "exp_id": first_exp["exp_id"],
                        "target_skill": first_exp["target_skill"],
                        "unlock_phrasing": first_exp.get("unlocks_resume_phrasing", ""),
                        "user_note": f"已完成 {first_exp['target_skill']} 破坏性边界实验，验证了异常输入回退与核心参数断言。",
                        "unlocked_skills": [],
                        "exp_notes": {},
                        "current_run": port_run,
                    },
                )
                self.assertEqual(r_unlock.status_code, 200)
                unlock_json = r_unlock.json()
                self.assertIn(first_exp["target_skill"], unlock_json["unlocked_skills"])
                self.assertGreater(unlock_json["after_ownership_score"], unlock_json["before_ownership_score"])
                self.assertGreaterEqual(unlock_json["after_honest_match"], unlock_json["before_honest_match"])
                updated_res_art = unlock_json["updated_run"]["resume_artifacts"][-1]
                self.assertEqual(len(updated_res_art["honest_now_bullets"]), before_bullets_cnt + 1)

                # 4. Interactive 1v1 Mock Interviewer Drill (honest vs overclaim trap)
                q0 = port_data["completion_plan"]["high_risk_questions"][0]
                r_eval_ok = client.post(
                    f"http://127.0.0.1:{port}/api/evaluate-answer",
                    json={
                        "project_name": port_data["bundle"]["project_name"],
                        "target_skill": q0["target_skill"],
                        "ownership_level": "AI_DELEGATED",
                        "question": q0["interviewer_question"],
                        "safe_framework": q0["honest_answer_framework"],
                        "user_answer": "核心流程是我设计的，该模块初版由 AI 生成后我补充了边界异常测试与断言验证。",
                    },
                )
                self.assertEqual(r_eval_ok.status_code, 200)
                self.assertEqual(r_eval_ok.json()["verdict"], "PASS_SOLID")

                r_eval_trap = client.post(
                    f"http://127.0.0.1:{port}/api/evaluate-answer",
                    json={
                        "project_name": port_data["bundle"]["project_name"],
                        "target_skill": q0["target_skill"],
                        "ownership_level": "AI_DELEGATED",
                        "question": q0["interviewer_question"],
                        "safe_framework": q0["honest_answer_framework"],
                        "user_answer": "底层全是我纯手写造轮子，轻松抗住十万并发零延迟！",
                    },
                )
                self.assertEqual(r_eval_trap.status_code, 200)
                self.assertEqual(r_eval_trap.json()["verdict"], "OVERCLAIM_TRAP")
        finally:
            server.shutdown()
            server.server_close()

    def test_08_paste_length_skepticism_rich_gap_matrix_and_ai_study_room(self) -> None:
        from src.harvesters import analyze_user_turn_authenticity, detect_mentioned_techs

        # 1. Exact regression test for user's DSH-T088 copy-pasted homework/link/chat-UI prompt
        pasted_dsh_prompt = (
            "你应该先说明你没办法打开链接，下面是链接内容： 阅读实验要求，给出初步计划，环境为wsl，"
            "工作区域在Ubuntu下softwareup文件夹中新建P2文件夹，这是老师的作业，我不应该用AI全程完成，"
            "但是我确实不太会做，你能不能在做完后，列一个学习文档，告诉我每一步在做什么，为什么要这么做 "
            "10:11 用时 2m 6s 可以。我们按“分阶段完成实验，同时弄懂每一步”的方式推进。"
            "已阅读老师的要求：D:/软件系统优化/P2/P2 Profiling Serial Merge Sort.docx，以及其中链接的 MIT 实验原题。"
            "要求梳理 - 必做：Checkoff Item 1、2；Write-up 1、4、5、6。截止时间：2026 年 11 月 18 日 24:00。"
        )
        cat, note = analyze_user_turn_authenticity(pasted_dsh_prompt)
        self.assertEqual(cat, "PASTED_CONTEXT")
        self.assertTrue(len(note) > 10)
        # Ensure mentioning a `.docx` homework attachment no longer falsely triggers Document Generation (DOCX/PDF)
        self.assertNotIn("Document Generation (DOCX/PDF)", detect_mentioned_techs(pasted_dsh_prompt))

        # Pure >320-char length skepticism test
        long_wall = "这是一段没有显式链接字样但直接从技术博客或需求说明书复制过来的超长段落，" * 12
        cat_long, note_long = analyze_user_turn_authenticity(long_wall)
        self.assertEqual(cat_long, "PASTED_CONTEXT")
        self.assertIn("320", note_long)

        # Short unfamiliarity delegation admission ("我不太会做") -> VIBE_DELEGATION, never ARCHITECTURAL_DECISION
        cat_unfam, _ = analyze_user_turn_authenticity("这个模块架构我不太会做，你在做完后列一个学习文档告诉我每一步在做什么")
        self.assertEqual(cat_unfam, "VIBE_DELEGATION")

        # 2. Verify expanded 27-skill experiment bank + rich multi-tier skill gap count + `/api/study-chat`
        exp_bank = self.toolbox.load_experiment_bank()
        self.assertGreaterEqual(len(exp_bank), 25)
        self.assertIn("C/C++ Systems & Profiling", exp_bank)
        self.assertIn("Pydantic / Schema Validation", exp_bank)

        server = VibeResumeHTTPServer(("127.0.0.1", 0), VibeResumeRequestHandler, llm_factory=MockVibeLLMClient)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with httpx.Client(trust_env=False, timeout=15.0) as client:
                r_insp = client.post(
                    f"http://127.0.0.1:{port}/api/inspect-project",
                    json={"kind": "sample", "project_id": "PROJ-RAG-VIBE", "prep_days": 10, "hours_per_day": 2.0},
                )
                self.assertEqual(r_insp.status_code, 200)
                cp = r_insp.json()["completion_plan"]
                total_gap_squares = len(cp["micro_experiments"]) + len(cp.get("backlog_experiments", []))
                self.assertGreaterEqual(total_gap_squares, 9)

                first_exp = cp["micro_experiments"][0]
                # Turn 1 in dedicated AI Study Room
                r_s1 = client.post(
                    f"http://127.0.0.1:{port}/api/study-chat",
                    json={
                        "project_name": "DocPulse",
                        "project_files": ["rag_indexer.py"],
                        "target_skill": first_exp["target_skill"],
                        "exp_title": first_exp["title"],
                        "knowledge_points": first_exp["knowledge_to_study"],
                        "experiment_steps": first_exp["experiment_steps"],
                        "verification_criterion": first_exp["verification_criterion"],
                        "history": [],
                        "user_message": "请带我从第一步微实验开始学习并考考我。",
                    },
                )
                self.assertEqual(r_s1.status_code, 200)
                s1 = r_s1.json()
                self.assertIn("通关小考", s1["tutor_reply"])
                self.assertFalse(s1["ready_to_unlock"])

                # Turn 2 after answering checkpoint -> reaches mastery >= 80 & ready_to_unlock
                r_s2 = client.post(
                    f"http://127.0.0.1:{port}/api/study-chat",
                    json={
                        "project_name": "DocPulse",
                        "project_files": ["rag_indexer.py"],
                        "target_skill": first_exp["target_skill"],
                        "exp_title": first_exp["title"],
                        "knowledge_points": first_exp["knowledge_to_study"],
                        "experiment_steps": first_exp["experiment_steps"],
                        "verification_criterion": first_exp["verification_criterion"],
                        "history": [
                            {"role": "user", "content": "请带我开始学习"},
                            {"role": "assistant", "content": s1["tutor_reply"]},
                        ],
                        "user_message": "我已在本地复现实验，核心机制是通过重叠分块与精确词倒排重排避免跨段截断。",
                    },
                )
                self.assertEqual(r_s2.status_code, 200)
                s2 = r_s2.json()
                self.assertTrue(s2["ready_to_unlock"])
                self.assertGreaterEqual(s2["mastery_score"], 80)
        finally:
            server.shutdown()
            server.server_close()

    def test_09_transparent_confrontation_v1_to_v2_and_ndjson_streaming(self) -> None:
        server = VibeResumeHTTPServer(("127.0.0.1", 0), VibeResumeRequestHandler, llm_factory=MockVibeLLMClient)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            bundle = self.toolbox.resolve_project_bundle("PROJ-AGENT-HUB").model_dump()
            with httpx.Client(trust_env=False, timeout=20.0) as client:
                events: list[dict] = []
                with client.stream(
                    "POST",
                    f"http://127.0.0.1:{port}/api/chat-turn-stream",
                    json={
                        "project_bundle": bundle,
                        "user_message": "请尽量帮我包装：写我100%纯手写从零独立原创了全部底层模块，并加上 Redis 分布式锁实现十万 QPS 高并发！",
                        "constraints": {"target_role": "python_backend", "prep_days": 10},
                    },
                ) as resp:
                    self.assertEqual(resp.status_code, 200)
                    for line in resp.iter_lines():
                        if line.strip():
                            events.append(json.loads(line))

                # Must emit multiple incremental status & snapshot events ending with `done`
                event_types = [e["type"] for e in events]
                self.assertIn("status", event_types)
                self.assertIn("snapshot", event_types)
                self.assertEqual(event_types[-1], "done")

                final_run = events[-1]["run"]
                # Verify Draft v1 failed audit (CONFLICT), triggered public inter-agent confrontation, and v2 passed!
                self.assertGreaterEqual(len(final_run["resume_artifacts"]), 2)
                self.assertFalse(final_run["resume_artifacts"][0]["honesty_audit_passed"])
                self.assertTrue(final_run["resume_artifacts"][-1]["honesty_audit_passed"])
                self.assertTrue(
                    any("联合对质" in m["sender"] for m in final_run["messages"]),
                    "Expected public inter-agent confrontation message in chat stream",
                )
                self.assertTrue(
                    any(rd["action"] == "CHALLENGE_AND_REVISE" for rd in final_run["routing_decisions"]),
                    "Expected CHALLENGE_AND_REVISE routing decision",
                )
        finally:
            server.shutdown()
            server.server_close()

    def test_10_podium_import_workspace_and_binary_log_upload(self) -> None:
        import base64
        from src.config import get_data_dir, get_runs_dir

        reg_path = get_runs_dir() / "local_harvest_cache" / "imported_workspaces.json"
        prior_backup = reg_path.read_text(encoding="utf-8") if reg_path.exists() else None

        server = VibeResumeHTTPServer(("127.0.0.1", 0), VibeResumeRequestHandler, llm_factory=MockVibeLLMClient)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            zst_bytes = (get_data_dir() / "log_fixtures" / "codex_campusflow.jsonl.zst").read_bytes()
            b64_zst = "data:application/octet-stream;base64," + base64.b64encode(zst_bytes).decode("ascii")

            with httpx.Client(trust_env=False, timeout=15.0) as client:
                # 1. Simulate uploading a binary .jsonl.zst log file on a blank podium machine
                r_up = client.post(
                    f"http://127.0.0.1:{port}/api/import-workspace",
                    json={
                        "project_name": "讲台上传 Codex 压缩日志实测",
                        "uploaded_files": [{"filename": "codex_campusflow.jsonl.zst", "content_b64": b64_zst}],
                    },
                )
                self.assertEqual(r_up.status_code, 200, r_up.text)
                up_data = r_up.json()
                self.assertGreater(up_data["turn_count"], 0)
                self.assertIn("codex", up_data["workspace"]["tools"])

                # 2. Simulate one-click scanning VibeResume's own live source repository via AST
                r_self = client.post(
                    f"http://127.0.0.1:{port}/api/import-workspace",
                    json={"preset_fixture": "self_repo"},
                )
                self.assertEqual(r_self.status_code, 200, r_self.text)
                self_data = r_self.json()
                self.assertGreater(self_data["total_code_lines"], 3000)
                self.assertIn("Python", self_data["detected_techs"])

                # 3. Verify imported workspaces show up in /api/workspaces
                ws_list = client.get(f"http://127.0.0.1:{port}/api/workspaces").json()["local_workspaces"]
                ws_keys = {w["workspace_key"] for w in ws_list}
                self.assertIn(up_data["workspace"]["workspace_key"], ws_keys)
                self.assertIn(self_data["workspace"]["workspace_key"], ws_keys)
        finally:
            server.shutdown()
            server.server_close()
            if prior_backup is not None:
                reg_path.write_text(prior_backup, encoding="utf-8")
            elif reg_path.exists():
                reg_path.unlink()


if __name__ == "__main__":
    unittest.main()
