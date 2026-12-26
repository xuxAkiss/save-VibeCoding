"""Recompute benchmark_summary.{json,md} and benchmark_comparison.png from existing real TC-01..05 run logs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Settings, get_charts_dir, get_data_dir, get_runs_dir
from src.exporter import generate_benchmark_comparison_chart
from src.schemas import RunRecord


def main() -> None:
    presets = json.loads((get_data_dir() / "preset_scenarios.json").read_text(encoding="utf-8"))
    settings = Settings.load()
    rows = []

    for sc in presets["scenarios"]:
        sid = sc["scenario_id"]
        dyn_rec = RunRecord(**json.loads((get_runs_dir() / f"{sid}_dynamic.json").read_text(encoding="utf-8")))
        rr_rec = RunRecord(**json.loads((get_runs_dir() / f"{sid}_baseline.json").read_text(encoding="utf-8")))
        dm = dyn_rec.metrics
        bm = rr_rec.metrics
        assert dm is not None and bm is not None

        rows.append(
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

    chart_path = generate_benchmark_comparison_chart(rows, get_charts_dir() / "benchmark_comparison.png")
    (get_runs_dir() / "benchmark_summary.json").write_text(
        json.dumps({"model": settings.deepseek_model, "chart_path": chart_path, "scenarios": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    dyn_pass_cnt = sum(1 for r in rows if r["dynamic_passed"])
    rr_pass_cnt = sum(1 for r in rows if r["baseline_passed"])
    md = [
        "# VibeResume 动态调度 vs 固定轮询对照实验汇总报告",
        "",
        f"- **评测模型**：`{settings.deepseek_model}`",
        f"- **案例总数**：`{len(rows)}`（覆盖正常协作+方向纠偏、条件中途突变、虚假高并发与代写夸大双重纠偏、无关杂音隔离、不可解诚实停机）",
        f"- **任务综合通过率**：动态调度 **`{dyn_pass_cnt}/{len(rows)}`** vs 固定4角色轮询 **`{rr_pass_cnt}/{len(rows)}`**",
        "",
        "| 案例 | 场景类型 | 动态通过 | 基线通过 | 动态证据完整性 | 基线证据完整性 | 动态纠偏拦截率 | 基线纠偏拦截率 | 动态 Tokens (调用数) | 基线 Tokens (调用数) |",
        "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        d_blk = f"{r['dynamic_error_blocking_rate']}%" if r["dynamic_error_blocking_rate"] is not None else "N/A"
        b_blk = f"{r['baseline_error_blocking_rate']}%" if r["baseline_error_blocking_rate"] is not None else "N/A"
        md.append(
            f"| `{r['scenario_id']}` | {r['category']} | "
            f"{'PASS' if r['dynamic_passed'] else 'FAIL'} | {'PASS' if r['baseline_passed'] else 'FAIL'} | "
            f"{r['dynamic_evidence_rate']}% | {r['baseline_evidence_rate']}% | "
            f"{d_blk} | {b_blk} | "
            f"{r['dynamic_tokens']} ({r['dynamic_calls']}) | {r['baseline_tokens']} ({r['baseline_calls']}) |"
        )
    md.append("\n## 基线未通过原因说明\n")
    for r in rows:
        if r["baseline_failures"]:
            md.append(f"- **`{r['scenario_id']}`**：{'；'.join(r['baseline_failures'])}")

    (get_runs_dir() / "benchmark_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Refreshed benchmark_summary.json and benchmark_summary.md")


if __name__ == "__main__":
    main()
