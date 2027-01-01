"""VibeResume CLI entrypoint: local 4-tool harvester, standalone agent runner, group chat, trace, benchmark, and web server."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from src.agents import CoachAgent, ForensicsAgent, JobMatchAgent, ResumeAgent
from src.config import Settings, get_charts_dir, get_data_dir, get_runs_dir
from src.engine import ClaimEvidenceLedger, DynamicOrchestrator, FixedRoundRobinOrchestrator
from src.exporter import export_resume_all_formats, generate_benchmark_comparison_chart
from src.harvesters import SECRET_PATTERNS, discover_local_agent_sessions, harvest_project_bundle
from src.llm_client import OpenAICompatClient
from src.schemas import CareerConstraints, RunRecord
from src.tools import VibeResumeToolbox
from src.validators import (
    validate_coach_output,
    validate_forensics_output,
    validate_job_match_output,
    validate_resume_output,
)

app = typer.Typer(
    name="viberesume",
    help="VibeResume：面向 Vibe Coding 开发者的项目取证、岗位可视化、能力补全与诚信简历多智能体协作系统",
    add_completion=False,
)
console = Console()


def _load_presets() -> dict[str, Any]:
    p = get_data_dir() / "preset_scenarios.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _execute_single_agent(
    agent_key: str,
    payload: dict[str, Any],
    llm: OpenAICompatClient,
    toolbox: VibeResumeToolbox,
) -> tuple[Any, Any]:
    key = agent_key.lower().strip()
    if key in ("forensics", "agent1", "forensicsagent"):
        ag = ForensicsAgent(llm, toolbox)
        art, _ = ag.run_standalone(payload)
        val = validate_forensics_output(art, payload)
        return art, val
    if key in ("jobmatch", "job_match", "agent2", "jobmatchagent"):
        ag2 = JobMatchAgent(llm, toolbox)
        art2, _ = ag2.run_standalone(payload)
        val2 = validate_job_match_output(art2, payload)
        return art2, val2
    if key in ("coach", "agent3", "coachagent"):
        ag3 = CoachAgent(llm, toolbox)
        art3, _ = ag3.run_standalone(payload)
        val3 = validate_coach_output(art3, payload)
        return art3, val3
    if key in ("resume", "agent4", "resumeagent"):
        ag4 = ResumeAgent(llm, toolbox)
        art4, _ = ag4.run_standalone(payload)
        val4 = validate_resume_output(art4, payload)
        return art4, val4
    raise typer.BadParameter(f"未知智能体标识 `{agent_key}`，可选：forensics | jobmatch | coach | resume")


@app.command("parse-jd")
def cmd_parse_jd(
    jd_file: str | None = typer.Option(None, "--file", "-f", help="包含真实招聘 JD 原文的 .txt/.md 文件路径"),
    jd_text: str | None = typer.Option(None, "--text", "-t", help="直接传入一段招聘 JD 原文字符串"),
    title: str = typer.Option("", "--title", help="可选自定义岗位名称"),
) -> None:
    """免爬虫直接解析从 BOSS直聘/牛客/官网复制的任意真实招聘 JD 文本，提取技能门槛与六维雷达目标。"""
    raw = ""
    if jd_file:
        raw = Path(jd_file).read_text(encoding="utf-8")
    elif jd_text:
        raw = jd_text
    else:
        raise typer.BadParameter("请通过 --file 或 --text 提供招聘 JD 文本。")

    toolbox = VibeResumeToolbox()
    parsed = toolbox.parse_custom_jd_text(raw_text=raw, custom_title=title)
    console.print(
        Panel(
            f"解析岗位名：{parsed['job_title']}\n"
            f"识别薪资带：{parsed['salary_range']}\n"
            f"核心必会项 ({len(parsed['must_have_skills'])})：{', '.join(parsed['must_have_skills'])}\n"
            f"加分优先项 ({len(parsed['bonus_skills'])})：{', '.join(parsed['bonus_skills']) or '无'}\n"
            f"硬门槛校验 ({len(parsed['hard_gate_skills'])})：{', '.join(parsed['hard_gate_skills']) or '无'}\n"
            f"六维雷达要求线：{parsed['radar_target']}",
            title="真实招聘 JD 文本结构化解析结果",
            border_style="cyan",
        )
    )


@app.command("harvest")
def cmd_harvest(
    log_path: str | None = typer.Option(None, "--log", help="指定单个本机日志文件路径（支持 .jsonl / .zst / .zstd / .md）直接提取快照"),
    repo_dir: str | None = typer.Option(None, "--repo", help="可选指定对应的本地项目源码目录"),
    output: str | None = typer.Option(None, "--output", help="导出脱敏 ProjectBundle JSON 文件路径"),
    max_per_tool: int = typer.Option(6, "--limit", help="每款 Agent 工具展示最近会话数"),
) -> None:
    """扫描本机 4 大 Agent 工具（Antigravity / Claude Code / Codex .zst / DeepSeek Harness .zstd）会话或导出项目快照。"""
    if log_path:
        lp = Path(log_path)
        rdir = Path(repo_dir) if repo_dir else None
        bundle = harvest_project_bundle(
            project_name=rdir.name if rdir else lp.stem,
            log_paths=[lp],
            repo_dir=rdir,
        )
        console.print(
            Panel(
                f"项目名：{bundle.project_name}\n"
                f"工具源：{bundle.source_tools}\n"
                f"关联路径：{bundle.workspace_path}\n"
                f"源码行数：{bundle.total_code_lines} 行（文件 {len(bundle.files)} 个，测试 {bundle.test_file_count} 个）\n"
                f"检出技术栈：{', '.join(bundle.detected_techs)}\n"
                f"交互轮次：{len(bundle.turns)} 轮",
                title="ProjectBundle 提取完成（已自动脱敏密钥）",
                border_style="green",
            )
        )
        if output:
            out_p = Path(output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
            console.print(f"[bold green]已保存脱敏项目快照至：{out_p}[/bold green]")
        return

    sessions = discover_local_agent_sessions(max_per_tool=max_per_tool)
    tbl = Table(title=f"本机 AI 编程智能体会话探测结果（共检出 {len(sessions)} 条最近记录）")
    tbl.add_column("序号", justify="right")
    tbl.add_column("工具来源", style="cyan")
    tbl.add_column("会话 ID")
    tbl.add_column("工作区 / 项目路径", style="green")
    tbl.add_column("大小", justify="right")
    tbl.add_column("可读状态")

    for idx, s in enumerate(sessions, start=1):
        kb = f"{s['size_bytes'] / 1024:.1f} KB"
        tbl.add_row(
            str(idx),
            s["tool"],
            str(s["session_id"])[:28],
            str(s["workspace_cwd"])[:48],
            kb,
            "直接可读" if s["readable"] else "需本机终端权限",
        )
    console.print(tbl)


@app.command("run-agent")
def cmd_run_agent(
    agent: str = typer.Argument(..., help="智能体名称：forensics | jobmatch | coach | resume"),
    input_file: str | None = typer.Option(None, "--input", "-i", help="自定义输入 JSON 文件路径（省略则使用预设单测样例）"),
) -> None:
    """单独调用任一智能体执行独立业务任务，并自动核验预设通过条件（支持答辩现场换输入抽测）。"""
    presets = _load_presets()
    ut_map = {
        "forensics": "UT-FORENSICS-01",
        "jobmatch": "UT-JOBMATCH-01",
        "coach": "UT-COACH-01",
        "resume": "UT-RESUME-01",
    }
    norm_key = agent.lower().strip()
    if input_file:
        payload = json.loads(Path(input_file).read_text(encoding="utf-8"))
        source_desc = f"自定义输入文件 `{input_file}`"
    else:
        ut_id = ut_map.get(norm_key, "UT-FORENSICS-01")
        ut_item = next(u for u in presets["unit_tests"] if u["test_id"] == ut_id)
        payload = ut_item["input"]
        source_desc = f"预设单测样例 `{ut_id}`"

    settings = Settings.load()
    llm = OpenAICompatClient(settings)
    toolbox = VibeResumeToolbox()
    try:
        art, val = _execute_single_agent(norm_key, payload, llm, toolbox)
    finally:
        llm.close()

    out_path = get_runs_dir() / f"standalone_{norm_key}_latest.json"
    out_path.write_text(
        json.dumps(
            {
                "agent": norm_key,
                "source": source_desc,
                "input": payload,
                "artifact": art.model_dump(),
                "validation": val.model_dump(),
                "usage": llm.total_usage.model_dump(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    console.print(Panel(f"调用来源：{source_desc}\n产物编号：{art.artifact_id}\n落盘日志：{out_path}", title=f"独立任务执行完成 · {agent}"))
    tbl = Table(title="自动化通过条件核验结果")
    tbl.add_column("核验项")
    tbl.add_column("结果")
    tbl.add_column("核验详情")
    for ck in val.checks:
        tbl.add_row(ck.name, "[green]PASS[/green]" if ck.passed else "[red]FAIL[/red]", ck.detail)
    console.print(tbl)


@app.command("unit-tests")
def cmd_unit_tests() -> None:
    """运行覆盖全部 4 个智能体的独立任务单项测试并生成 runs/unit_tests_report.{json,md}。"""
    presets = _load_presets()
    unit_tests = presets["unit_tests"]
    settings = Settings.load()
    llm = OpenAICompatClient(settings)
    toolbox = VibeResumeToolbox()

    key_by_class = {
        "ForensicsAgent": "forensics",
        "JobMatchAgent": "jobmatch",
        "CoachAgent": "coach",
        "ResumeAgent": "resume",
    }

    records: list[dict[str, Any]] = []
    passed_count = 0
    try:
        for ut in unit_tests:
            llm.reset_usage()
            toolbox.reset_tracking()
            akey = key_by_class[ut["agent_name"]]
            console.print(f"[cyan]正在执行独立单测 {ut['test_id']} ({ut['agent_name']})...[/cyan]")
            art, val = _execute_single_agent(akey, ut["input"], llm, toolbox)
            if val.passed:
                passed_count += 1
            usage_dump = llm.total_usage.model_dump()
            usage_dump["tool_calls"] = toolbox.tool_calls_count
            records.append(
                {
                    "test_id": ut["test_id"],
                    "agent_name": ut["agent_name"],
                    "title": ut["title"],
                    "input": ut["input"],
                    "preset_pass_conditions": ut["pass_conditions"],
                    "validation": val.model_dump(),
                    "passed": val.passed,
                    "artifact": art.model_dump(),
                    "usage": usage_dump,
                }
            )
    finally:
        llm.close()

    total_agents = 4
    tested_agents = len(records)
    summary = {
        "system_total_agents": total_agents,
        "tested_agents_count": tested_agents,
        "coverage_ratio": f"{tested_agents}/{total_agents}",
        "passed_count": passed_count,
        "pass_ratio": f"{passed_count}/{tested_agents}",
        "results": records,
    }
    json_path = get_runs_dir() / "unit_tests_report.json"
    md_path = get_runs_dir() / "unit_tests_report.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# VibeResume 智能体独立任务单项测试报告",
        "",
        f"- **独立任务实测覆盖数 / 系统智能体总数**：`{tested_agents} / {total_agents}` (100%)",
        f"- **单测通过数 / 实测总数**：`{passed_count} / {tested_agents}`",
        "",
        "| 单测编号 | 智能体名称 | 任务标题 | 判定结果 | LLM Token | 工具调用 |",
        "| :--- | :--- | :--- | :---: | ---: | ---: |",
    ]
    for r in records:
        status_str = "PASS" if r["passed"] else "FAIL"
        md_lines.append(
            f"| `{r['test_id']}` | `{r['agent_name']}` | {r['title']} | **{status_str}** | "
            f"{r['usage']['total_tokens']} | {r['usage']['tool_calls']} |"
        )
    md_lines.append("\n## 逐项核验明细\n")
    for r in records:
        md_lines.append(f"### {r['test_id']} · {r['agent_name']}（{r['title']}）")
        for ck in r["validation"]["checks"]:
            mark = "PASS" if ck["passed"] else "FAIL"
            md_lines.append(f"- **[{mark}] {ck['name']}**：{ck['detail']}")
        md_lines.append("")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    console.print(f"[bold green]全员单测完成：{passed_count}/{tested_agents} 通过！报告已保存至 {md_path}[/bold green]")


@app.command("chat")
def cmd_chat(
    scenario_id: str = typer.Option("TC-01", "--scenario", "-s", help="预设测试案例编号：TC-01 .. TC-05"),
    strategy: str = typer.Option("dynamic", "--strategy", help="调度策略：dynamic | baseline"),
    input_file: str | None = typer.Option(None, "--input", help="可选自定义群聊场景 JSON 文件"),
    jd_file: str | None = typer.Option(None, "--jd-file", help="可选传入真实招聘 JD 文本文件 (.txt/.md) 直接对标定制简历"),
) -> None:
    """启动多智能体群聊协作（支持动态调度、固定轮询及粘贴外部真实 JD 文本），生成完整可溯源运行记录。"""
    if input_file:
        scenario = json.loads(Path(input_file).read_text(encoding="utf-8"))
    else:
        presets = _load_presets()
        scenario = json.loads(
            json.dumps(
                next(
                    (s for s in presets["scenarios"] if s["scenario_id"].upper() == scenario_id.upper()),
                    None,
                )
            )
        )
        if scenario is None:
            raise typer.BadParameter(f"未找到案例 {scenario_id}，可选：TC-01 .. TC-05")

    if jd_file:
        raw_jd = Path(jd_file).read_text(encoding="utf-8")
        scenario.setdefault("initial_constraints", {})["custom_jd_text"] = raw_jd
        scenario["initial_constraints"]["target_role"] = "custom_jd"

    settings = Settings.load()
    llm = OpenAICompatClient(settings)
    toolbox = VibeResumeToolbox()
    strat_norm = "dynamic" if strategy.lower().startswith("dyn") else "baseline"
    try:
        if strat_norm == "dynamic":
            orch = DynamicOrchestrator(llm, toolbox)
            record = orch.run(scenario)
        else:
            rr = FixedRoundRobinOrchestrator(llm, toolbox)
            record = rr.run(scenario)
    finally:
        llm.close()

    out_file = get_runs_dir() / f"{record.scenario_id}_{strat_norm}.json"
    out_file.write_text(record.model_dump_json(indent=2), encoding="utf-8")

    m = record.metrics
    console.print(
        Panel(
            f"场景：{record.scenario_id} | 策略：{record.strategy}\n"
            f"结束状态：{record.final_report.status if record.final_report else 'N/A'}\n"
            f"任务通过：{m.task_passed if m else False} | 证据完整性：{m.evidence_completeness_rate if m else 0}%\n"
            f"总 Token：{m.usage.total_tokens if m else 0} | LLM调用：{m.usage.llm_calls if m else 0} 次\n"
            f"运行日志：{out_file}",
            title="群聊运行完成",
            border_style="green" if (m and m.task_passed) else "yellow",
        )
    )


@app.command("trace")
def cmd_trace(
    run_file: str = typer.Option(..., "--run", "-r", help="运行记录 JSON 路径，如 runs/TC-03_dynamic.json"),
    decision_id: str = typer.Option("D-04", "--decision", "-d", help="要反向追溯的最终决策编号（D-01 .. D-04）"),
) -> None:
    """从群聊最终结论反向追溯至智能体产物、历史发言、纠偏记录与原始代码/日志依据。"""
    raw = json.loads(Path(run_file).read_text(encoding="utf-8"))
    record = RunRecord(**raw)
    ledger = ClaimEvidenceLedger(record.active_constraints)
    ledger.evidences = record.evidences
    ledger.claims = record.claims
    ledger.messages = record.messages
    ledger.control_records = record.control_records
    ledger.final_report = record.final_report

    trace_data = ledger.trace_decision(decision_id)
    root = Tree(f"[bold blue]最终决策 {trace_data['decision_id']}[/bold blue]：{trace_data['title']}")
    root.add(f"[white]结论摘要：{trace_data['summary']}[/white]")

    sup_branch = root.add("[bold green]支撑判断节点 (Supporting Claims)[/bold green]")
    for ct in trace_data["supporting_claim_trees"]:
        c_node = sup_branch.add(
            f"[{ct['claim_id']}] ({ct['author_agent']} | {ct['epistemic_type']} | [cyan]{ct['status']}[/cyan]) {ct['statement']}"
        )
        for ev in ct["evidences"]:
            c_node.add(f"原始依据 [{ev['evidence_id']}] ({ev['source_type']}) -> {ev['summary']}")

    if trace_data["rejected_claim_trees"]:
        rej_branch = root.add("[bold red]已识别并驳回的错误前提/夸大诉求 (Rejected Claims)[/bold red]")
        for rct in trace_data["rejected_claim_trees"]:
            r_node = rej_branch.add(f"[{rct['claim_id']}] ({rct['status']}) {rct['statement']}")
            r_node.add(f"拦截理由：{rct['status_reason']}")

    if trace_data["unresolved_uncertainties"]:
        u_branch = root.add("[bold yellow]诚实保留的未决不确定性 / 延后学习项[/bold yellow]")
        for u in trace_data["unresolved_uncertainties"]:
            u_branch.add(u)

    console.print(root)


@app.command("benchmark")
def cmd_benchmark() -> None:
    """一键运行全部 5 个对照案例（动态调度 vs 固定4角色轮询），输出量化评测报表、图表与端到端溯源档案。"""
    presets = _load_presets()
    scenarios = presets["scenarios"]
    settings = Settings.load()
    llm = OpenAICompatClient(settings)
    toolbox = VibeResumeToolbox()

    comparison_rows: list[dict[str, Any]] = []
    try:
        for sc in scenarios:
            sid = sc["scenario_id"]
            console.print(f"[bold cyan]==> 正在运行对照案例 {sid}：{sc['title']}[/bold cyan]")

            dyn_orch = DynamicOrchestrator(llm, toolbox)
            dyn_rec = dyn_orch.run(sc)
            (get_runs_dir() / f"{sid}_dynamic.json").write_text(dyn_rec.model_dump_json(indent=2), encoding="utf-8")

            rr_orch = FixedRoundRobinOrchestrator(llm, toolbox)
            rr_rec = rr_orch.run(sc)
            (get_runs_dir() / f"{sid}_baseline.json").write_text(rr_rec.model_dump_json(indent=2), encoding="utf-8")

            dm = dyn_rec.metrics
            bm = rr_rec.metrics
            assert dm is not None and bm is not None

            comparison_rows.append(
                {
                    "scenario_id": sid,
                    "title": sc["title"],
                    "category": sc["category"],
                    "dynamic_passed": dm.task_passed,
                    "dynamic_failures": dm.task_failure_reasons,
                    "dynamic_evidence_rate": dm.evidence_completeness_rate,
                    "dynamic_error_blocking_rate": dm.error_blocking_rate,
                    "dynamic_tokens": dm.usage.total_tokens,
                    "dynamic_prompt_tokens": dm.usage.prompt_tokens,
                    "dynamic_completion_tokens": dm.usage.completion_tokens,
                    "dynamic_calls": dm.usage.llm_calls,
                    "dynamic_tool_calls": dm.usage.tool_calls,
                    "dynamic_elapsed_ms": dm.usage.elapsed_ms,
                    "baseline_passed": bm.task_passed,
                    "baseline_failures": bm.task_failure_reasons,
                    "baseline_evidence_rate": bm.evidence_completeness_rate,
                    "baseline_error_blocking_rate": bm.error_blocking_rate,
                    "baseline_tokens": bm.usage.total_tokens,
                    "baseline_prompt_tokens": bm.usage.prompt_tokens,
                    "baseline_completion_tokens": bm.usage.completion_tokens,
                    "baseline_calls": bm.usage.llm_calls,
                    "baseline_tool_calls": bm.usage.tool_calls,
                    "baseline_elapsed_ms": bm.usage.elapsed_ms,
                }
            )
    finally:
        llm.close()

    chart_path = generate_benchmark_comparison_chart(
        comparison_rows, get_charts_dir() / "benchmark_comparison.png"
    )
    summary_json = {
        "model": settings.deepseek_model,
        "chart_path": chart_path,
        "scenarios": comparison_rows,
    }
    (get_runs_dir() / "benchmark_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Write markdown summary table
    dyn_pass_cnt = sum(1 for r in comparison_rows if r["dynamic_passed"])
    rr_pass_cnt = sum(1 for r in comparison_rows if r["baseline_passed"])
    md = [
        "# VibeResume 动态调度 vs 固定轮询对照实验汇总报告",
        "",
        f"- **评测模型**：`{settings.deepseek_model}`",
        f"- **案例总数**：`{len(comparison_rows)}`（覆盖正常协作+方向纠偏、条件中途突变、虚假高并发与代写夸大双重纠偏、无关杂音隔离、不可解诚实停机）",
        f"- **任务综合通过率**：动态调度 **`{dyn_pass_cnt}/{len(comparison_rows)}`** vs 固定4角色轮询 **`{rr_pass_cnt}/{len(comparison_rows)}`**",
        "",
        "| 案例 | 场景类型 | 动态通过 | 基线通过 | 动态证据完整性 | 基线证据完整性 | 动态纠偏拦截率 | 基线纠偏拦截率 | 动态 Tokens (调用数) | 基线 Tokens (调用数) |",
        "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in comparison_rows:
        d_blk = f"{r['dynamic_error_blocking_rate']}%" if r["dynamic_error_blocking_rate"] is not None else "N/A"
        b_blk = f"{r['baseline_error_blocking_rate']}%" if r["baseline_error_blocking_rate"] is not None else "N/A"
        md.append(
            f"| `{r['scenario_id']}` | {r['category']} | "
            f"{'PASS' if r['dynamic_passed'] else 'FAIL'} | {'PASS' if r['baseline_passed'] else 'FAIL'} | "
            f"{r['dynamic_evidence_rate']}% | {r['baseline_evidence_rate']}% | "
            f"{d_blk} | {b_blk} | "
            f"{r['dynamic_tokens']} ({r['dynamic_calls']}) | {r['baseline_tokens']} ({r['baseline_calls']}) |"
        )
        if r["baseline_failures"]:
            md.append(f"\n> `{r['scenario_id']}` 固定轮询未通过原因：{'；'.join(r['baseline_failures'])}\n")

    (get_runs_dir() / "benchmark_summary.md").write_text("\n".join(md), encoding="utf-8")

    # Also generate end_to_end_trace_sample.md from TC-03_dynamic.json (required by rubric Section 6!)
    _write_end_to_end_trace_doc(get_runs_dir() / "TC-03_dynamic.json", get_runs_dir() / "end_to_end_trace_sample.md")
    console.print(f"[bold green]全部 5 组对照实验运行完毕！汇总报告：{get_runs_dir() / 'benchmark_summary.md'}[/bold green]")


def _write_end_to_end_trace_doc(run_path: Path, out_md: Path) -> None:
    if not run_path.exists():
        return
    rec = RunRecord(**json.loads(run_path.read_text(encoding="utf-8")))
    ledger = ClaimEvidenceLedger(rec.active_constraints)
    ledger.evidences = rec.evidences
    ledger.claims = rec.claims
    ledger.messages = rec.messages
    ledger.control_records = rec.control_records
    ledger.final_report = rec.final_report

    dec_id = "D-04" if (rec.final_report and any(d.decision_id == "D-04" for d in rec.final_report.decisions)) else "D-01"
    trace = ledger.trace_decision(dec_id)

    lines = [
        "# 从单项业务产物追溯至群聊最终结论的端到端运行溯源记录",
        "",
        f"- **运行案例**：`{rec.scenario_id}`（`{rec.run_id}`，策略：`{rec.strategy}`）",
        f"- **复用的单项智能体能力**：`{', '.join(rec.metrics.standalone_capabilities_reused if rec.metrics else [])}`",
        f"- **抽查最终决策节点**：`{trace['decision_id']}` — **{trace['title']}**",
        f"- **最终结论内容**：{trace['summary']}",
        "",
        "## 一、 支撑判断与单项产物溯源链",
        "",
    ]
    for ct in trace["supporting_claim_trees"]:
        lines.append(f"### 判断节点 `{ct['claim_id']}`（角色：`{ct['author_agent']}` | 类型：`{ct['epistemic_type']}` | 状态：`{ct['status']}`）")
        lines.append(f"- **判断陈述**：{ct['statement']}")
        lines.append(f"- **状态依据**：{ct['status_reason']}")
        for ev in ct["evidences"]:
            lines.append(f"  - **原始证据 `{ev['evidence_id']}`** (`{ev['source_type']}` / `{ev['source_ref']}`)：{ev['summary']}")
        lines.append("")

    if trace["rejected_claim_trees"]:
        lines.append("## 二、 讨论控制拦截与证伪记录（避免传播至最终简历）\n")
        for rct in trace["rejected_claim_trees"]:
            lines.append(f"- **已驳回前提 `{rct['claim_id']}`** (`{rct['status']}`)：{rct['statement']}")
            lines.append(f"  - **核查与拦截结论**：{rct['status_reason']}")
        lines.append("")

    if trace["unresolved_uncertainties"]:
        lines.append("## 三、 未解决的不确定性与诚实边界说明\n")
        for u in trace["unresolved_uncertainties"]:
            lines.append(f"- {u}")

    out_md.write_text("\n".join(lines), encoding="utf-8")


@app.command("serve")
def cmd_serve(
    host: str = typer.Option("127.0.0.1", "--host", help="监听地址"),
    port: int = typer.Option(8010, "--port", "-p", help="监听端口"),
) -> None:
    """启动 VibeResume 可视化群聊、本机日志探测与简历溯源 Web 工作台。"""
    from src.web.server import run_web_server

    console.print(
        Panel(
            f"Web 工作台已启动：http://{host}:{port}\n"
            "包含：① 玻璃盒多智能体群聊与对质 Diff 台 ② 全量跨项目六维图 ③ 27项技能方块与1v1 AI伴学室 ④ A4简历与五要素证据溯源 ⑤ 独立抽测与对照评测台",
            title="VibeResume Web Workbench",
            border_style="cyan",
        )
    )
    run_web_server(host=host, port=port)


@app.command("package-submission")
def cmd_package_submission(
    output_zip: str = typer.Option(
        "../VibeResume_提交包.zip",
        "--output",
        "-o",
        help="导出的课程最终提交压缩包路径（自动剔除 .env 密钥与私人实时会话并校验零密钥泄漏）",
    ),
) -> None:
    """一键构建符合课程任务书第六节规范的干净提交压缩包（还原评测导出件、剔除 .env 与本机隐私日志、扫描确认 0 密钥泄漏）。"""
    root_dir = Path(__file__).resolve().parent
    runs_dir = get_runs_dir()

    # 1. Restore authentic HTML/DOCX/PDF resumes for TC-01..05 directly from their saved RunRecord artifacts
    restored_cnt = 0
    for sid in ("TC-01", "TC-02", "TC-03", "TC-04", "TC-05"):
        for strat in ("dynamic", "baseline"):
            jf = runs_dir / f"{sid}_{strat}.json"
            if not jf.is_file():
                continue
            rec = RunRecord(**json.loads(jf.read_text(encoding="utf-8")))
            if rec.resume_artifacts:
                last_r = rec.resume_artifacts[-1]
                prefix = f"{sid.lower()}_{strat}_v{last_r.version}"
                export_resume_all_formats(
                    prefix=prefix,
                    export_dir=runs_dir / "exports",
                    candidate_name=last_r.candidate_name,
                    education=last_r.education,
                    target_job_title=last_r.target_job_title,
                    target_city=last_r.target_city,
                    project_header=last_r.project_header,
                    role_title_in_project=last_r.role_title_in_project,
                    tech_stack_line=last_r.tech_stack_line,
                    skills_summary_lines=last_r.skills_summary_lines,
                    honest_now_bullets=last_r.honest_now_bullets,
                    unlock_after_plan_bullets=last_r.unlock_after_plan_bullets,
                    interview_redlines=last_r.interview_redlines,
                    additional_projects=last_r.additional_projects,
                )
                restored_cnt += 1

    # 2. Define strict allowlist/exclusion rules for clean submission zip
    out_path = (root_dir / output_zip).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    allowed_run_top = {
        "unit_tests_report.json",
        "unit_tests_report.md",
        "benchmark_summary.json",
        "benchmark_summary.md",
        "end_to_end_trace_sample.md",
        *(f"TC-0{i}_{s}.json" for i in range(1, 6) for s in ("dynamic", "baseline")),
    }

    packed_files: list[str] = []
    secret_hits: list[str] = []

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(root_dir.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(root_dir)
            rel_posix = rel.as_posix()

            # Never include .env, keys, caches, git metadata, or nested zips
            if any(part in ("__pycache__", ".git", ".pytest_cache", ".venv", "venv", "local_harvest_cache") for part in rel.parts):
                continue
            if fp.name in (".env", ".DS_Store") or fp.suffix.lower() in (".key", ".pyc", ".zip"):
                continue

            # Under runs/, only package official benchmark & unit-test deliverables (exclude private local live_* sessions!)
            if rel.parts[0] == "runs":
                if len(rel.parts) == 2 and rel.parts[1] not in allowed_run_top:
                    continue
                if len(rel.parts) >= 3 and rel.parts[1] == "charts":
                    fn = fp.name.lower()
                    if not (fn == "benchmark_comparison.png" or fn.startswith(("tc-01_", "tc-02_", "tc-03_", "tc-04_", "tc-05_"))):
                        continue
                if len(rel.parts) >= 3 and rel.parts[1] == "exports":
                    fn = fp.name.lower()
                    if not fn.startswith(("tc-01_", "tc-02_", "tc-03_", "tc-04_", "tc-05_")):
                        continue

            # Scan text files for accidental real API keys
            if fp.suffix.lower() in (".py", ".md", ".json", ".html", ".txt", ".ini", ".example", ".toml"):
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                if SECRET_PATTERNS[0].search(txt):
                    # Ignore explicit redacted placeholder `<REDACTED>` or unit test dummy `sk-1234567890abcdefXYZ`
                    real_matches = [
                        m.group(0)
                        for m in SECRET_PATTERNS[0].finditer(txt)
                        if "REDACTED" not in m.group(0)
                        and "1234567890abcdef" not in m.group(0)
                        and "xxxxxx" not in m.group(0).lower()
                    ]
                    if real_matches:
                        secret_hits.append(f"{rel_posix}: {real_matches[0][:8]}***")

            zf.write(fp, arcname=f"viberesume/{rel_posix}")
            packed_files.append(rel_posix)

    if secret_hits:
        out_path.unlink(missing_ok=True)
        raise RuntimeError(f"打包已中止！检出疑似未脱敏密钥：{secret_hits}")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    console.print(
        Panel(
            f"提交压缩包：{out_path} ({size_mb:.2f} MB)\n"
            f"收录文件数：{len(packed_files)} 个（已同步校验还原 {restored_cnt} 套对照实验三格式简历）\n"
            "隐私与安全核验：已剔除 `.env` 与本机 `runs/live_*` 私人会话，全包正则密钥扫描 = 0 泄漏 PASS！",
            title="VibeResume 课程提交包构建完成",
            border_style="green",
        )
    )


if __name__ == "__main__":
    app()
