"""Visualization chart generator (Matplotlib) and 3-format aesthetic resume exporter (HTML, DOCX, PDF)."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.config import sanitize_filename_slug
from src.schemas import JobRoleMatchItem, ProjectExperienceSection, ResumeBulletItem


# Configure Matplotlib Chinese font rendering
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_PDF_FONT_NAME: str | None = None


def _ensure_pdf_chinese_font() -> str:
    """Register a Chinese-capable font in ReportLab (Windows TTF/TTC or built-in CID fallback)."""
    global _PDF_FONT_NAME
    if _PDF_FONT_NAME is not None:
        return _PDF_FONT_NAME

    candidates = [
        (Path(r"C:\Windows\Fonts\msyh.ttc"), "MSYaHei", {"subfontIndex": 0}),
        (Path(r"C:\Windows\Fonts\simhei.ttf"), "SimHei", {}),
        (Path(r"C:\Windows\Fonts\simsun.ttc"), "SimSun", {"subfontIndex": 0}),
    ]
    for fpath, fname, kwargs in candidates:
        if fpath.exists():
            try:
                pdfmetrics.registerFont(TTFont(fname, str(fpath), **kwargs))
                _PDF_FONT_NAME = fname
                return fname
            except Exception:
                continue

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    _PDF_FONT_NAME = "STSong-Light"
    return _PDF_FONT_NAME


# ==================== Agent 2 Matplotlib Visualizations ====================

def generate_job_match_charts(
    prefix: str,
    output_dir: Path,
    role_matches: list[JobRoleMatchItem],
    radar_dimensions: list[str],
    radar_honest: list[float],
    radar_surface: list[float],
    radar_target: list[float],
    target_title: str,
) -> tuple[str, str]:
    """Generate dual-bar match chart and 6-dimension capability radar chart via Matplotlib."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = sanitize_filename_slug(prefix, "chart")
    bar_path = output_dir / f"{safe_prefix}_job_match.png"
    radar_path = output_dir / f"{safe_prefix}_capability_radar.png"

    # 1. Horizontal Grouped Bar Chart: Surface Vibe Match vs Honest Verified Match
    top_roles = role_matches[:6]
    labels = [r.job_title for r in reversed(top_roles)]
    surface_vals = [r.surface_match_score for r in reversed(top_roles)]
    honest_vals = [r.honest_match_score for r in reversed(top_roles)]

    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=160)
    y = np.arange(len(labels))
    height = 0.36

    bars_surface = ax.barh(
        y + height / 2,
        surface_vals,
        height,
        label="项目表面技术栈匹配度（含 AI 代写泡沫）",
        color="#93c5fd",
        edgecolor="#60a5fa",
    )
    bars_honest = ax.barh(
        y - height / 2,
        honest_vals,
        height,
        label="用户真实实证匹配度（经代码+Prompt核验）",
        color="#1d4ed8",
        edgecolor="#1e3a8a",
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlim(0, 108)
    ax.set_xlabel("岗位适配度得分 (0 - 100)", fontsize=10)
    ax.set_title("VibeResume 多岗位适配度对比：表面技术泡沫 vs 真实个人掌控度", fontsize=12, fontweight="bold", pad=12)
    ax.axvline(65, color="#10b981", linestyle="--", linewidth=1.1, alpha=0.75, label="稳妥投递参考线 (65分)")
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    for b in bars_surface:
        w = b.get_width()
        ax.text(w + 1.2, b.get_y() + b.get_height() / 2, f"{w:.0f}%", va="center", fontsize=8.5, color="#475569")
    for b in bars_honest:
        w = b.get_width()
        ax.text(w + 1.2, b.get_y() + b.get_height() / 2, f"{w:.0f}%", va="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")

    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(bar_path)
    plt.close(fig)

    # 2. 6-Dimension Capability Radar Chart
    dims = radar_dimensions or [
        "工程架构与模块化",
        "后端与数据库",
        "AI/LLM编排集成",
        "测试与排错掌控",
        "前端与交互可视化",
        "并发网络与基础",
    ]
    n = len(dims)
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    def _close_loop(vals: list[float]) -> list[float]:
        padded = (vals + [50.0] * n)[:n]
        return padded + padded[:1]

    v_honest = _close_loop(radar_honest)
    v_surface = _close_loop(radar_surface)
    v_target = _close_loop(radar_target)

    fig_r, ax_r = plt.subplots(figsize=(7.0, 6.8), subplot_kw={"polar": True}, dpi=160)
    ax_r.set_theta_offset(math.pi / 2)
    ax_r.set_theta_direction(-1)
    ax_r.set_xticks(angles[:-1])
    ax_r.set_xticklabels(dims, fontsize=9.5)
    ax_r.set_ylim(0, 100)
    ax_r.set_yticks([20, 40, 60, 80, 100])
    ax_r.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=7.5, color="#64748b")

    ax_r.plot(angles, v_target, color="#ef4444", linestyle="--", linewidth=1.8, label=f"目标岗位要求 ({target_title})")
    ax_r.fill(angles, v_target, color="#ef4444", alpha=0.07)

    ax_r.plot(angles, v_surface, color="#38bdf8", linestyle="-.", linewidth=1.6, label="项目表面栈覆盖（含AI代劳）")
    ax_r.fill(angles, v_surface, color="#38bdf8", alpha=0.12)

    ax_r.plot(angles, v_honest, color="#1d4ed8", linewidth=2.3, label="用户实证真实能力")
    ax_r.fill(angles, v_honest, color="#1d4ed8", alpha=0.24)

    ax_r.set_title("六维技术能力实证雷达图", fontsize=12, fontweight="bold", pad=22)
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), fontsize=8.8, frameon=True)
    fig_r.tight_layout()
    fig_r.savefig(radar_path)
    plt.close(fig_r)

    return str(bar_path), str(radar_path)


def generate_benchmark_comparison_chart(summary_rows: list[dict[str, Any]], output_path: Path) -> str:
    """Generate benchmark comparison chart (Dynamic vs Fixed Round-Robin Token & Pass metrics)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scenarios = [r["scenario_id"] for r in summary_rows]
    dyn_tokens = [r["dynamic_tokens"] for r in summary_rows]
    rr_tokens = [r["baseline_tokens"] for r in summary_rows]
    dyn_calls = [r["dynamic_calls"] for r in summary_rows]
    rr_calls = [r["baseline_calls"] for r in summary_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=160)
    x = np.arange(len(scenarios))
    w = 0.35

    ax1.bar(x - w / 2, dyn_tokens, w, label="动态调度 (Dynamic)", color="#2563eb")
    ax1.bar(x + w / 2, rr_tokens, w, label="固定4角色轮询 (Round-Robin)", color="#94a3b8")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios)
    ax1.set_ylabel("总 Token 消耗")
    ax1.set_title("各案例 Token 成本对比", fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.bar(x - w / 2, dyn_calls, w, label="动态调度 (Dynamic)", color="#0ea5e9")
    ax2.bar(x + w / 2, rr_calls, w, label="固定4角色轮询 (Round-Robin)", color="#cbd5e1")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios)
    ax2.set_ylabel("模型调用次数 (LLM Calls)")
    ax2.set_title("各案例 LLM 调用轮次对比", fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return str(output_path)


# ==================== Agent 4 Multi-Format Resume Exporters ====================

def export_resume_all_formats(
    prefix: str,
    export_dir: Path,
    candidate_name: str,
    education: str,
    target_job_title: str,
    target_city: str,
    project_header: str,
    role_title_in_project: str,
    tech_stack_line: str,
    skills_summary_lines: list[str],
    honest_now_bullets: list[ResumeBulletItem],
    unlock_after_plan_bullets: list[ResumeBulletItem],
    interview_redlines: list[str],
    additional_projects: list[ProjectExperienceSection] | None = None,
) -> dict[str, str]:
    """Export aesthetic resume in 3 formats: HTML (print-ready + interactive trace), DOCX, and PDF."""
    export_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = sanitize_filename_slug(prefix, "resume")
    html_path = export_dir / f"{safe_prefix}_resume.html"
    docx_path = export_dir / f"{safe_prefix}_resume.docx"
    pdf_path = export_dir / f"{safe_prefix}_resume.pdf"
    extra_projs = list(additional_projects or [])

    _write_resume_html(
        html_path=html_path,
        candidate_name=candidate_name,
        education=education,
        target_job_title=target_job_title,
        target_city=target_city,
        project_header=project_header,
        role_title_in_project=role_title_in_project,
        tech_stack_line=tech_stack_line,
        skills_summary_lines=skills_summary_lines,
        honest_now_bullets=honest_now_bullets,
        unlock_after_plan_bullets=unlock_after_plan_bullets,
        interview_redlines=interview_redlines,
        additional_projects=extra_projs,
    )
    _write_resume_docx(
        docx_path=docx_path,
        candidate_name=candidate_name,
        education=education,
        target_job_title=target_job_title,
        target_city=target_city,
        project_header=project_header,
        role_title_in_project=role_title_in_project,
        tech_stack_line=tech_stack_line,
        skills_summary_lines=skills_summary_lines,
        honest_now_bullets=honest_now_bullets,
        unlock_after_plan_bullets=unlock_after_plan_bullets,
        additional_projects=extra_projs,
    )
    _write_resume_pdf(
        pdf_path=pdf_path,
        candidate_name=candidate_name,
        education=education,
        target_job_title=target_job_title,
        target_city=target_city,
        project_header=project_header,
        role_title_in_project=role_title_in_project,
        tech_stack_line=tech_stack_line,
        skills_summary_lines=skills_summary_lines,
        honest_now_bullets=honest_now_bullets,
        unlock_after_plan_bullets=unlock_after_plan_bullets,
        additional_projects=extra_projs,
    )

    return {
        "html": str(html_path),
        "docx": str(docx_path),
        "pdf": str(pdf_path),
    }


def _write_resume_html(
    html_path: Path,
    candidate_name: str,
    education: str,
    target_job_title: str,
    target_city: str,
    project_header: str,
    role_title_in_project: str,
    tech_stack_line: str,
    skills_summary_lines: list[str],
    honest_now_bullets: list[ResumeBulletItem],
    unlock_after_plan_bullets: list[ResumeBulletItem],
    interview_redlines: list[str],
    additional_projects: list[ProjectExperienceSection] | None = None,
) -> None:
    esc = html.escape
    skills_li = "\n".join(f"<li>{esc(line)}</li>" for line in skills_summary_lines)

    honest_li_parts: list[str] = []
    for b in honest_now_bullets:
        ev_badges = " ".join(f'<span class="ev-tag">{esc(eid)}</span>' for eid in b.evidence_ids)
        honest_li_parts.append(
            f'<li>{esc(b.text)} <span class="trace-meta">{ev_badges}</span></li>'
        )
    honest_li = "\n".join(honest_li_parts)

    extra_proj_blocks: list[str] = []
    for ep in (additional_projects or []):
        ep_lis = "\n".join(
            f'<li>{esc(b.text)} <span class="trace-meta">{" ".join(f"<span class=ev-tag>{esc(e)}</span>" for e in b.evidence_ids)}</span></li>'
            for b in ep.bullets
        )
        extra_proj_blocks.append(
            f'<div style="margin-top:14px;">'
            f'<div class="proj-bar"><span>{esc(ep.project_header)}</span><span>{esc(ep.role_title_in_project)}</span></div>'
            f'<div class="tech-line">技术栈：{esc(ep.tech_stack_line)}</div>'
            f'<ul class="bullet-list">{ep_lis}</ul>'
            f'</div>'
        )
    extra_projs_html = "\n".join(extra_proj_blocks)

    unlock_section = ""
    if unlock_after_plan_bullets:
        u_items: list[str] = []
        for b in unlock_after_plan_bullets:
            exp_tag = f"需完成 {esc(b.required_exp_id or 'EXP-01')}"
            ev_badges = " ".join(f'<span class="ev-tag">{esc(eid)}</span>' for eid in b.evidence_ids)
            u_items.append(
                f'<li><span class="ev-tag">{exp_tag}</span> {esc(b.text)} <span class="trace-meta">{ev_badges}</span></li>'
            )
        unlock_section = f"""
        <section class="audit-only-box">
          <h2>微实验完成后可解锁条目（仅审阅视图可见，打印自动隐藏）</h2>
          <ul class="bullet-list">{''.join(u_items)}</ul>
        </section>
        """

    redline_section = ""
    if interview_redlines:
        r_items = "".join(f"<li>{esc(r)}</li>" for r in interview_redlines)
        redline_section = f"""
        <section class="audit-only-box">
          <h2>面试应答边界备注（仅审阅视图可见，打印自动隐藏）</h2>
          <ul class="bullet-list">{r_items}</ul>
        </section>
        """

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>{esc(candidate_name)} - {esc(target_job_title)}</title>
<style>
  :root {{
    --ink: #18181b;
    --secondary: #52525b;
    --muted: #71717a;
    --border: #e4e4e7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px 12px 48px;
    background: #f3f3f5;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    color: var(--ink);
    line-height: 1.6;
  }}
  .toolbar {{
    max-width: 780px;
    margin: 0 auto 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #ffffff;
    border: 1px solid var(--border);
    padding: 8px 14px;
    border-radius: 6px;
    font-size: 12.5px;
    color: var(--secondary);
  }}
  .toolbar button {{
    border: 1px solid #d4d4d8;
    background: #18181b;
    color: #fff;
    padding: 5px 12px;
    border-radius: 5px;
    cursor: pointer;
    font-size: 12px;
    margin-left: 6px;
  }}
  .toolbar button.secondary {{
    background: #fff;
    color: var(--ink);
  }}
  .page {{
    max-width: 780px;
    margin: 0 auto;
    background: #ffffff;
    border: 1px solid var(--border);
    padding: 40px 48px;
  }}
  header {{
    border-bottom: 1.5px solid var(--ink);
    padding-bottom: 12px;
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
  }}
  header h1 {{
    margin: 0;
    font-size: 24px;
    font-weight: 700;
  }}
  .target-role {{
    font-size: 13.5px;
    color: var(--secondary);
    margin-top: 3px;
  }}
  .meta-right {{
    text-align: right;
    font-size: 12.5px;
    color: var(--secondary);
  }}
  section {{ margin-bottom: 18px; }}
  h2 {{
    font-size: 13.5px;
    font-weight: 700;
    color: var(--ink);
    border-bottom: 1px solid var(--border);
    padding-bottom: 4px;
    margin: 0 0 8px 0;
    letter-spacing: 0.02em;
  }}
  .proj-bar {{
    display: flex;
    justify-content: space-between;
    font-weight: 600;
    font-size: 13.5px;
    margin-bottom: 3px;
  }}
  .tech-line {{
    font-size: 12.5px;
    color: var(--secondary);
    margin-bottom: 8px;
  }}
  .bullet-list {{
    margin: 0;
    padding-left: 18px;
    font-size: 13px;
    color: #27272a;
  }}
  .bullet-list li {{ margin-bottom: 5px; }}
  .trace-meta {{ display: inline-block; margin-left: 4px; }}
  .ev-tag {{
    background: #f4f4f5;
    color: var(--secondary);
    border: 1px solid var(--border);
    border-radius: 3px;
    padding: 0 5px;
    font-size: 11px;
    font-family: Consolas, monospace;
  }}
  .audit-only-box {{
    border-top: 1px solid var(--border);
    padding-top: 12px;
    color: var(--secondary);
  }}
  body.clean-mode .trace-meta,
  body.clean-mode .audit-only-box {{
    display: none !important;
  }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    .toolbar, .trace-meta, .audit-only-box {{ display: none !important; }}
    .page {{ border: none; padding: 10mm 12mm; max-width: 100%; }}
  }}
</style>
</head>
<body>
  <div class="toolbar">
    <div>简历文档预览</div>
    <div>
      <button class="secondary" onclick="document.body.classList.toggle('clean-mode')">切换 纯净稿 / 证据锚点</button>
      <button onclick="window.print()">打印 / 导出 PDF</button>
    </div>
  </div>

  <div class="page">
    <header>
      <div>
        <h1>{esc(candidate_name)}</h1>
        <div class="target-role">求职意向：{esc(target_job_title)}（{esc(target_city)}）</div>
      </div>
      <div class="meta-right">
        <div>{esc(education)}</div>
      </div>
    </header>

    <section>
      <h2>教育背景</h2>
      <div class="proj-bar">
        <span>{esc(education)}</span>
        <span style="font-weight:400;color:var(--secondary);font-size:12.5px;">数据结构、操作系统、计算机网络、数据库、云计算</span>
      </div>
    </section>

    <section>
      <h2>技术能力</h2>
      <ul class="bullet-list">
        {skills_li}
      </ul>
    </section>

    <section>
      <h2>项目经历</h2>
      <div class="proj-bar">
        <span>{esc(project_header)}</span>
        <span>{esc(role_title_in_project)}</span>
      </div>
      <div class="tech-line">技术栈：{esc(tech_stack_line)}</div>
      <ul class="bullet-list">
        {honest_li}
      </ul>
      {extra_projs_html}
    </section>

    {unlock_section}
    {redline_section}
  </div>
</body>
</html>
"""
    html_path.write_text(doc, encoding="utf-8")


def _write_resume_docx(
    docx_path: Path,
    candidate_name: str,
    education: str,
    target_job_title: str,
    target_city: str,
    project_header: str,
    role_title_in_project: str,
    tech_stack_line: str,
    skills_summary_lines: list[str],
    honest_now_bullets: list[ResumeBulletItem],
    unlock_after_plan_bullets: list[ResumeBulletItem],
    additional_projects: list[ProjectExperienceSection] | None = None,
) -> None:
    document = docx.Document()
    for sec in document.sections:
        sec.top_margin = Inches(0.6)
        sec.bottom_margin = Inches(0.6)
        sec.left_margin = Inches(0.7)
        sec.right_margin = Inches(0.7)

    normal_style = document.styles["Normal"]
    normal_style.font.name = "Microsoft YaHei"
    normal_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal_style.font.size = Pt(10.5)

    title_p = document.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run_name = title_p.add_run(f"{candidate_name}\n")
    run_name.bold = True
    run_name.font.size = Pt(20)
    run_name.font.color.rgb = RGBColor(15, 23, 42)

    run_sub = title_p.add_run(f"求职意向：{target_job_title}（{target_city}）  |  {education}")
    run_sub.font.size = Pt(10.5)
    run_sub.font.color.rgb = RGBColor(29, 78, 216)

    def _add_sec_heading(title: str) -> None:
        p = document.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(f"▌ {title}")
        r.bold = True
        r.font.size = Pt(12)
        r.font.color.rgb = RGBColor(15, 23, 42)

    _add_sec_heading("技术能力清单（经代码与交互日志实证核验）")
    for line in skills_summary_lines:
        p = document.add_paragraph(line, style="List Bullet")
        p.paragraph_format.space_after = Pt(2)

    _add_sec_heading("项目经历（当前可诚实投递版）")
    ph = document.add_paragraph()
    r_ph = ph.add_run(f"{project_header}    |    {role_title_in_project}")
    r_ph.bold = True
    r_ph.font.size = Pt(11)

    pt = document.add_paragraph()
    r_pt = pt.add_run(f"技术栈：{tech_stack_line}")
    r_pt.italic = True
    r_pt.font.color.rgb = RGBColor(71, 85, 105)

    for b in honest_now_bullets:
        p = document.add_paragraph(b.text, style="List Bullet")
        p.paragraph_format.space_after = Pt(3)

    for ep in (additional_projects or []):
        ph2 = document.add_paragraph()
        ph2.paragraph_format.space_before = Pt(6)
        r_ph2 = ph2.add_run(f"{ep.project_header}    |    {ep.role_title_in_project}")
        r_ph2.bold = True
        r_ph2.font.size = Pt(11)
        pt2 = document.add_paragraph()
        r_pt2 = pt2.add_run(f"技术栈：{ep.tech_stack_line}")
        r_pt2.italic = True
        r_pt2.font.color.rgb = RGBColor(71, 85, 105)
        for b in ep.bullets:
            p2 = document.add_paragraph(b.text, style="List Bullet")
            p2.paragraph_format.space_after = Pt(3)

    if unlock_after_plan_bullets:
        _add_sec_heading("能力补全后可解锁进阶条目（附微实验编号）")
        for b in unlock_after_plan_bullets:
            tag = f"[{b.required_exp_id or 'EXP'}] "
            p = document.add_paragraph(tag + b.text, style="List Bullet")
            p.paragraph_format.space_after = Pt(2)

    document.save(str(docx_path))


def _write_resume_pdf(
    pdf_path: Path,
    candidate_name: str,
    education: str,
    target_job_title: str,
    target_city: str,
    project_header: str,
    role_title_in_project: str,
    tech_stack_line: str,
    skills_summary_lines: list[str],
    honest_now_bullets: list[ResumeBulletItem],
    unlock_after_plan_bullets: list[ResumeBulletItem],
    additional_projects: list[ProjectExperienceSection] | None = None,
) -> None:
    font_name = _ensure_pdf_chinese_font()
    styles = getSampleStyleSheet()

    name_style = ParagraphStyle(
        "ResumeName",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=19,
        leading=24,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=3,
    )
    sub_style = ParagraphStyle(
        "ResumeSub",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1d4ed8"),
        spaceAfter=8,
    )
    sec_style = ParagraphStyle(
        "ResumeSec",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=11.5,
        leading=16,
        textColor=colors.HexColor("#0f172a"),
        backColor=colors.HexColor("#f1f5f9"),
        borderPadding=(3, 5, 3, 5),
        spaceBefore=8,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "ResumeBody",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9.6,
        leading=14.5,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=3,
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )
    esc = html.escape
    story: list[Any] = [
        Paragraph(f"<b>{esc(candidate_name)}</b>", name_style),
        Paragraph(f"求职意向：{esc(target_job_title)}（{esc(target_city)}） | {esc(education)}", sub_style),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0f172a"), spaceAfter=6),
        Paragraph("<b>技术能力清单（经代码与交互日志实证核验）</b>", sec_style),
    ]

    for line in skills_summary_lines:
        story.append(Paragraph(f"• {esc(line)}", body_style))

    story.append(Paragraph("<b>核心项目经历（当前可诚实投递版）</b>", sec_style))
    proj_tbl = Table(
        [[Paragraph(f"<b>{esc(project_header)}</b>", body_style), Paragraph(esc(role_title_in_project), body_style)]],
        colWidths=[118 * mm, 58 * mm],
    )
    proj_tbl.setStyle(
        TableStyle(
            [
                ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(proj_tbl)
    story.append(Paragraph(f"<i>已核实技术栈：{esc(tech_stack_line)}</i>", body_style))
    story.append(Spacer(1, 2 * mm))

    for b in honest_now_bullets:
        story.append(Paragraph(f"• {esc(b.text)}", body_style))

    for ep in (additional_projects or []):
        story.append(Spacer(1, 3 * mm))
        ep_tbl = Table(
            [[Paragraph(f"<b>{esc(ep.project_header)}</b>", body_style), Paragraph(esc(ep.role_title_in_project), body_style)]],
            colWidths=[118 * mm, 58 * mm],
        )
        ep_tbl.setStyle(
            TableStyle(
                [
                    ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 1),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        story.append(ep_tbl)
        story.append(Paragraph(f"<i>已核实技术栈：{esc(ep.tech_stack_line)}</i>", body_style))
        for b in ep.bullets:
            story.append(Paragraph(f"• {esc(b.text)}", body_style))

    if unlock_after_plan_bullets:
        story.append(Paragraph("<b>进阶解锁储备条目（完成微实验后解锁）</b>", sec_style))
        for b in unlock_after_plan_bullets:
            story.append(Paragraph(f"• [{esc(b.required_exp_id or 'EXP')}] {esc(b.text)}", body_style))

    doc.build(story)
