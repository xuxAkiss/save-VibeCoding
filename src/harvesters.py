"""Multi-source coding agent log harvesters and repository AST static scanner.

Supports zero-dependency parsing of:
1. Antigravity (`transcript.jsonl`)
2. Claude Code (`projects/*/*.jsonl`)
3. OpenAI Codex (`sessions/**/*.jsonl.zst` or `.jsonl` via Python 3.14 stdlib `compression.zstd`)
4. DeepSeek Harness (`sessions/**/session.v4.jsonl.zstd` + `storages/workspace.json` via `compression.zstd`)
5. Continue / Markdown exported chat logs (`.json` / `.md`)
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

try:
    from compression import zstd as _stdlib_zstd  # Python 3.14+ stdlib (PEP 784)
except ImportError:
    _stdlib_zstd = None  # type: ignore[assignment]

from src.config import sanitize_filename_slug
from src.schemas import NormalizedTurn, ProjectBundle, RepoFileSummary


# ==================== Canonical Skill Dictionary ====================

TECH_RULES: list[tuple[str, str, list[str]]] = [
    ("Python", "backend", [r"\bpython\b", r"\.py\b", r"pyproject\.toml"]),
    ("Pydantic / Schema Validation", "engineering", [r"\bpydantic\b", r"\bbasemodel\b", r"json_schema", r"schema\s*校验"]),
    ("HTTPX / REST API Client", "backend", [r"\bhttpx\b", r"\brequests\b", r"trust_env", r"rest\s*api", r"chat/completions"]),
    ("HTTP Server / Web Backend", "backend", [r"http\.server", r"threadinghttpserver", r"\bflask\b", r"\bfastapi\b", r"\bdjango\b", r"路由", r"后端接口"]),
    ("SQLite / SQL Database", "backend", [r"\bsqlite3?\b", r"\bsqlalchemy\b", r"\bpostgres\b", r"\bmysql\b", r"\bsql\b", r"数据表", r"建表"]),
    ("Asyncio / Concurrency", "fundamentals", [r"\basyncio\b", r"\bthreading\b", r"threadpool", r"并发", r"锁", r"异步"]),
    ("AST / Static Code Analysis", "engineering", [r"\bast\.parse\b", r"\bast\b", r"静态扫描", r"语法树", r"静态分析"]),
    ("LLM Prompt & Structured Output", "ai_agent", [r"json_object", r"response_format", r"system_prompt", r"提示词", r"结构化输出", r"tool_calls"]),
    ("Multi-Agent Orchestration", "ai_agent", [r"orchestrator", r"多智能体", r"动态调度", r"状态机", r"群聊", r"agent"]),
    ("Evidence Ledger / DAG Traceability", "ai_agent", [r"ledger", r"证据链", r"反向溯源", r"dag", r"claim"]),
    ("RAG / Vector Retrieval", "ai_agent", [r"\bfaiss\b", r"\bchromadb\b", r"\bmilvus\b", r"\brag\b", r"向量检索", r"embedding", r"chunk"]),
    ("HTML/CSS/JS Interactive UI", "frontend", [r"\.html\b", r"\.css\b", r"\bjavascript\b", r"\bfetch\(", r"前端", r"svg", r"dom"]),
    ("React / Vue Frontend", "frontend", [r"\breact\b", r"\bvue\b", r"\bvite\b", r"\bnext\.js\b", r"tsx\b"]),
    ("Matplotlib / Data Visualization", "data", [r"\bmatplotlib\b", r"\b radar\b", r"雷达图", r"可视化", r"柱状图", r"echarts"]),
    ("Pandas / NumPy Data Processing", "data", [r"\bpandas\b", r"\bnumpy\b", r"dataframe", r"数据清洗"]),
    ("Document Generation (DOCX/PDF)", "engineering", [r"python-docx", r"\breportlab\b", r"\bpymupdf\b", r"\bfitz\b", r"\bpdfplumber\b", r"导出\s*pdf", r"生成\s*pdf", r"导出\s*docx", r"导出简历"]),
    ("Unit Testing & Verification", "testing", [r"\bunittest\b", r"\bpytest\b", r"单测", r"单元测试", r"断言", r"通过条件"]),
    ("CLI Tooling (Typer/Argparse)", "engineering", [r"\btyper\b", r"\bargparse\b", r"\brich\b", r"命令行"]),
    ("PyTorch / Model Fine-tuning", "ai_algorithm", [r"\btorch\b", r"\bpytorch\b", r"\blora\b", r"微调", r"反向传播", r"训练模型"]),
    ("Scikit-Learn / Classical ML", "ai_algorithm", [r"\bsklearn\b", r"scikit-learn", r"randomforest", r"xgboost", r"特征工程", r"交叉验证"]),
    ("C/C++ Systems & Profiling", "fundamentals", [r"\bcachegrind\b", r"\bvalgrind\b", r"\bperf\s+record\b", r"\bperf\s+report\b", r"makefile", r"\bgcc\b", r"\bclang\b", r"汇编"]),
    ("Linux / WSL & Git Workflow", "engineering", [r"\bwsl2?\b", r"\bubuntu\b", r"git\s+branch", r"git\s+merge", r"github\s+actions", r"ci/cd"]),
    ("Redis / Distributed Cache", "distributed", [r"\bredis\b", r"分布式锁", r"缓存击穿"]),
    ("Kafka / Message Queue", "distributed", [r"\bkafka\b", r"\brabbitmq\b", r"消息队列", r"削峰"]),
    ("Docker / Kubernetes Microservices", "distributed", [r"\bdocker\b", r"\bkubernetes\b", r"\bk8s\b", r"微服务", r"service\s*mesh", r"云原生", r"容器化"]),
    ("Java / Spring Ecosystem", "backend", [r"\bjava\b", r"\bspring\s*boot\b", r"\bspring\s*cloud\b", r"\bmybatis\b", r"\bjvm\b"]),
    ("Go / C++ High-Perf Backend", "fundamentals", [r"\bgolang\b", r"\bgo语言\b", r"\bc\+\+\b", r"\bgrpc\b", r"\bprotobuf\b"]),
]


SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(sk-[A-Za-z0-9_\-]{12,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9_\-\.]{12,})", re.IGNORECASE),
    re.compile(r"((?:API_KEY|SECRET|TOKEN|PASSWORD)\s*=\s*)([^\s\"']+)", re.IGNORECASE),
]


def redact_sensitive_text(text: str) -> str:
    """Mask API keys, bearer tokens, and secret assignments before persisting or analyzing."""
    if not text:
        return ""
    cleaned = text
    cleaned = SECRET_PATTERNS[0].sub("sk-<REDACTED>", cleaned)
    cleaned = SECRET_PATTERNS[1].sub("Bearer <REDACTED>", cleaned)
    cleaned = SECRET_PATTERNS[2].sub(r"\1<REDACTED>", cleaned)
    return cleaned


def detect_mentioned_techs(text: str) -> list[str]:
    """Return canonical technology names mentioned in a prompt, file, or dependency string."""
    if not text:
        return []
    lowered = text.lower()
    found: list[str] = []
    for canonical, _cat, patterns in TECH_RULES:
        if any(re.search(pat, lowered) for pat in patterns):
            found.append(canonical)
    return found


def get_tech_category(tech_name: str) -> str:
    for canonical, cat, _ in TECH_RULES:
        if canonical == tech_name:
            return cat
    return "engineering"


# ==================== Deterministic User Prompt Intent Classifier ====================

ARCH_KEYWORDS = (
    "架构", "设计", "不要用", "改用", "避免", "状态机", "约束", "schema", "接口", "模块",
    "trust_env", "sqlite", "threadinghttpserver", "pydantic", "字段", "职责", "回跳", "调度",
    "分层", "确定性", "工具", "标准库", "目录", "数据结构", "逻辑", "解耦", "零依赖", "配置",
    "architecture", "constraint", "refactor", "schema", "decouple", "deterministic",
)

DEBUG_KEYWORDS = (
    "报错", "bug", "修复", "单测", "测试", "校验", "边界", "异常", "超时", "死锁", "冲突",
    "为什么", "不对", "漏了", "核对", "复核", "验证", "拦截", "乱码", "重定位", "traceback",
    "error", "fix", "unittest", "assert", "edge case", "timeout",
)

DELEGATION_SHORT_PHRASES = {
    "继续", "可以", "好的", "开始", "行", "ok", "yes", "go ahead", "没问题", "跑一下", "帮我写",
}

EXPLICIT_PASTE_PATTERNS: tuple[str, ...] = (
    "下面是链接内容",
    "以下是链接",
    "链接内容：",
    "下面是题目",
    "题目要求如下",
    "作业要求如下",
    "实验要求如下",
    "要求梳理",
    "- 必做：",
    "- 选做：",
    "checkoff item",
    "write-up",
    "截止时间：",
    "已阅读老师的要求",
    "评分标准：",
)

CHAT_TRANSCRIPT_PASTE_RE = re.compile(
    r"(\d{1,2}:\d{2}\s*用时\s*\d+\s*[ms分秒]|thought\s+for\s+\d+\s*s|thinking\s+process:)",
    re.IGNORECASE,
)

UNFAMILIAR_DELEGATION_RE = re.compile(
    r"(不太会做|我不会做|我不太懂|完全不会|帮我直接写一个完整|一键生成全部|全部帮我写好|你直接搞定|不用问我直接写|写个好看的页面就行|在做完后.*列一个学习文档|告诉我每一步在做什么|阅读实验要求[，,\s]*给出初步计划)",
    re.IGNORECASE,
)


def analyze_user_turn_authenticity(
    text: str,
) -> tuple[Literal["ARCHITECTURAL_DECISION", "DEBUG_REVIEW", "VIBE_DELEGATION", "PASTED_CONTEXT"], str]:
    """Deterministically classify a user prompt while applying length skepticism & copy-paste detection.

    Returns `(intent_category, paste_skepticism_note)`.
    - Flags copy-pasted external specs/links/chat-transcripts and abnormally long (>320 char) dumps as `PASTED_CONTEXT`
      so technical nouns inside pasted text never inflate the user's personal architectural mastery.
    - Flags self-admitted unfamiliarity / full-AI delegation (`不太会做`, `在做完后列学习文档`) as `VIBE_DELEGATION`.
    """
    cleaned = text.strip()
    lower = cleaned.lower()
    char_len = len(cleaned)
    if not cleaned or lower in DELEGATION_SHORT_PHRASES:
        return "VIBE_DELEGATION", ""

    # Exempt verified micro-experiment unlock records explicitly generated by VibeResume Lab
    if cleaned.startswith("[微实验验收 "):
        return "ARCHITECTURAL_DECISION", ""

    # 1. Explicit copy-paste markers (links, homework rubrics, copied AI chat UI transcripts with `10:11 用时 2m 6s`)
    has_chat_paste = bool(CHAT_TRANSCRIPT_PASTE_RE.search(cleaned))
    paste_hit = next((kw for kw in EXPLICIT_PASTE_PATTERNS if kw in lower), None)
    if has_chat_paste or (paste_hit is not None and char_len >= 120):
        marker_desc = "历史对话UI时间戳转贴" if has_chat_paste else f"外部题面/链接特征「{paste_hit}」"
        return (
            "PASTED_CONTEXT",
            f"长度与来源质疑（{char_len} 字）：检出{marker_desc}，判定为外部内容复制粘贴，不计入个人架构/排错实证。",
        )

    # 2. Pure length & document-structure skepticism (overly long prompts are almost always pasted docs/logs/specs)
    non_empty_lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    line_cnt = len(non_empty_lines)
    bullet_lines = sum(1 for ln in non_empty_lines if re.match(r"^([-*•]|\d+[\.、])\s*", ln.strip()))
    code_fences = cleaned.count("```")

    if char_len > 320:
        return (
            "PASTED_CONTEXT",
            f"触发超长 Prompt 长度质疑（单条达 {char_len} 字 / {line_cnt} 行，超出人工手写交互阈值 320 字），高度疑似复制粘贴外部文档或报错日志，已剥离实证加权。",
        )
    if (char_len > 220 and (line_cnt >= 5 or bullet_lines >= 3)) or (code_fences >= 2 and char_len > 200):
        return (
            "PASTED_CONTEXT",
            f"触发结构化长文本质疑（{char_len} 字 / {line_cnt} 行 / {bullet_lines} 条列表），疑似转贴外部需求或代码块，不计入个人主导决策。",
        )

    # 3. Self-admitted unfamiliarity or asking AI to do the task and explain afterwards
    if UNFAMILIAR_DELEGATION_RE.search(cleaned):
        return (
            "VIBE_DELEGATION",
            "Prompt 中包含交由 AI 全程规划/实现或自述尚不熟悉的特征，归入待补全委派轮次。",
        )

    arch_hits = sum(1 for kw in ARCH_KEYWORDS if kw in lower)
    debug_hits = sum(1 for kw in DEBUG_KEYWORDS if kw in lower)

    if arch_hits >= 2 or (arch_hits >= 1 and char_len >= 45):
        return "ARCHITECTURAL_DECISION", ""
    if debug_hits >= 1 and char_len >= 18:
        return "DEBUG_REVIEW", ""
    if arch_hits == 1:
        return "ARCHITECTURAL_DECISION", ""
    return "VIBE_DELEGATION", ""


def classify_user_turn_intent(
    text: str,
) -> Literal["ARCHITECTURAL_DECISION", "DEBUG_REVIEW", "VIBE_DELEGATION", "PASTED_CONTEXT"]:
    """Deterministically classify a user's prompt turn by engineering ownership depth & paste authenticity."""
    cat, _note = analyze_user_turn_authenticity(text)
    return cat


def _build_user_turn(
    turn_id: str,
    source_tool: Literal["antigravity", "claude_code", "codex", "deepseek_harness", "continue", "generic"],
    raw_text: str,
    timestamp: str = "",
) -> NormalizedTurn:
    """Create a NormalizedTurn for a user message with length/paste skepticism applied."""
    cat, note = analyze_user_turn_authenticity(raw_text)
    # Do NOT attribute technologies buried inside copy-pasted external documents to the user's own voice!
    mentioned = [] if cat == "PASTED_CONTEXT" else detect_mentioned_techs(raw_text)
    return NormalizedTurn(
        turn_id=turn_id,
        source_tool=source_tool,
        role="user",
        text=raw_text[:1500],
        intent_category=cat,
        paste_skepticism_note=note,
        char_length=len(raw_text.strip()),
        mentioned_techs=mentioned,
        timestamp=timestamp,
    )


# ==================== Low-level File & Cross-Python Zstd Helpers ====================

def _decompress_zstd_bytes(raw_bytes: bytes) -> bytes:
    """Decompress `.zst` / `.zstd` bytes across Python 3.10–3.14+ (stdlib `compression.zstd`, `zstandard`, `pyzstd`, or `zstd` CLI)."""
    if _stdlib_zstd is not None:
        return _stdlib_zstd.decompress(raw_bytes)
    try:
        import zstandard as _zstd_pkg  # type: ignore[import-not-found]
        dctx = _zstd_pkg.ZstdDecompressor()
        with dctx.stream_reader(raw_bytes) as reader:
            return reader.read()
    except ImportError:
        pass
    try:
        import pyzstd as _pyzstd  # type: ignore[import-not-found]
        return _pyzstd.decompress(raw_bytes)
    except ImportError:
        pass
    try:
        proc = subprocess.run(
            ["zstd", "-d", "-c"],
            input=raw_bytes,
            capture_output=True,
            timeout=10,
            check=True,
        )
        return proc.stdout
    except Exception as exc:
        raise RuntimeError(
            "解压 Codex/DeepSeek Harness 的 .zst/.zstd 日志需 Python 3.14+ 或安装 `pip install zstandard`"
        ) from exc


def read_jsonl_records(path: Path, max_records: int = 2000) -> list[dict[str, Any]]:
    """Read plain `.jsonl` or Zstandard-compressed `.jsonl.zst` / `.jsonl.zstd` records."""
    raw_bytes = path.read_bytes()
    lower_name = path.name.lower()
    if lower_name.endswith(".zst") or lower_name.endswith(".zstd"):
        text = _decompress_zstd_bytes(raw_bytes).decode("utf-8", errors="replace")
    else:
        text = raw_bytes.decode("utf-8", errors="replace")

    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        if len(records) >= max_records:
            break
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                records.append(obj)
        except json.JSONDecodeError:
            continue
    return records


def decode_dsh_workspace_dirname(dirname: str) -> str:
    """Decode DeepSeek Harness `--D-~8F6F~4EF6...--` UTF-16 hex folder names into readable paths."""
    stripped = dirname.strip("-")
    decoded = re.sub(
        r"~([0-9A-Fa-f]{4})",
        lambda m: chr(int(m.group(1), 16)),
        stripped,
    )
    # Restore drive colon on Windows e.g. D-foo -> D:\foo
    if len(decoded) >= 2 and decoded[0].isalpha() and decoded[1] == "-":
        decoded = f"{decoded[0]}:\\" + decoded[2:].replace("-", "\\")
    return decoded


def _strip_antigravity_wrappers(content: str) -> tuple[str, str]:
    """Extract pure user prompt and workspace path from Antigravity `<USER_REQUEST>` blocks."""
    workspace = ""
    ws_match = re.search(r"Active Workspaces:\s*-\s*([^\r\n<]+)", content)
    if ws_match:
        workspace = ws_match.group(1).strip()

    req_match = re.search(r"<USER_REQUEST>([\s\S]*?)</USER_REQUEST>", content)
    if req_match:
        user_text = req_match.group(1).strip()
    else:
        user_text = re.sub(r"<ADDITIONAL_METADATA>[\s\S]*?</ADDITIONAL_METADATA>", "", content)
        user_text = re.sub(r"<USER_SETTINGS_CHANGE>[\s\S]*?</USER_SETTINGS_CHANGE>", "", user_text).strip()
    return redact_sensitive_text(user_text), workspace


# ==================== 4 Real Agent Tool Log Parsers ====================

def parse_antigravity_log(path: Path) -> tuple[str, list[NormalizedTurn]]:
    """Parse Antigravity `.system_generated/logs/transcript.jsonl`."""
    records = read_jsonl_records(path)
    turns: list[NormalizedTurn] = []
    detected_cwd = ""
    seq = 0

    for rec in records:
        source = str(rec.get("source", ""))
        rec_type = str(rec.get("type", ""))
        ts = str(rec.get("created_at", ""))

        if source == "USER_EXPLICIT" and rec_type == "USER_INPUT":
            raw_content = str(rec.get("content", ""))
            clean_text, ws = _strip_antigravity_wrappers(raw_content)
            if ws and not detected_cwd:
                detected_cwd = ws
            if clean_text:
                seq += 1
                turns.append(_build_user_turn(f"AGY-T{seq:03d}", "antigravity", clean_text, ts))
        elif source == "MODEL" and rec_type == "PLANNER_RESPONSE":
            tcalls_raw = rec.get("tool_calls") or []
            tool_names: list[str] = []
            touched: list[str] = []
            for tc in tcalls_raw:
                if isinstance(tc, dict):
                    tname = str(tc.get("name", ""))
                    if tname:
                        tool_names.append(tname)
                    args = tc.get("args") or {}
                    if isinstance(args, dict):
                        p = args.get("Path") or args.get("path")
                        if isinstance(p, str):
                            touched.append(p.strip('"'))
            content_text = redact_sensitive_text(str(rec.get("content", "")))
            if tool_names or content_text:
                seq += 1
                turns.append(
                    NormalizedTurn(
                        turn_id=f"AGY-T{seq:03d}",
                        source_tool="antigravity",
                        role="assistant",
                        text=content_text[:800],
                        intent_category="ASSISTANT_ACTION",
                        tool_calls=tool_names,
                        touched_files=touched,
                        mentioned_techs=detect_mentioned_techs(content_text + " " + " ".join(touched)),
                        timestamp=ts,
                    )
                )

    return detected_cwd, turns


def parse_claude_code_log(path: Path) -> tuple[str, list[NormalizedTurn]]:
    """Parse Claude Code `projects/*/*.jsonl` session transcripts."""
    records = read_jsonl_records(path)
    turns: list[NormalizedTurn] = []
    detected_cwd = ""
    seq = 0

    for rec in records:
        if not detected_cwd and isinstance(rec.get("cwd"), str):
            detected_cwd = rec["cwd"]
        rec_type = str(rec.get("type", ""))
        ts = str(rec.get("timestamp", ""))
        msg = rec.get("message")
        if not isinstance(msg, dict):
            continue

        if rec_type == "user" and str(msg.get("role", "")) == "user":
            origin = rec.get("origin") or {}
            # Skip synthetic tool_result blocks if origin exists and isn't human
            if isinstance(origin, dict) and origin.get("kind") not in (None, "human"):
                continue
            content = msg.get("content")
            texts: list[str] = []
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "text":
                        texts.append(str(blk.get("text", "")))
            joined = redact_sensitive_text("\n".join(t for t in texts if t).strip())
            if joined:
                seq += 1
                turns.append(_build_user_turn(f"CLD-T{seq:03d}", "claude_code", joined, ts))
        elif rec_type == "assistant" and str(msg.get("role", "")) == "assistant":
            content = msg.get("content")
            texts = []
            tool_names: list[str] = []
            touched: list[str] = []
            if isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text":
                        texts.append(str(blk.get("text", "")))
                    elif btype == "tool_use":
                        tname = str(blk.get("name", ""))
                        if tname:
                            tool_names.append(tname)
                        inp = blk.get("input") or {}
                        if isinstance(inp, dict):
                            fp = inp.get("file_path") or inp.get("path")
                            if isinstance(fp, str):
                                touched.append(fp)
            joined = redact_sensitive_text("\n".join(t for t in texts if t).strip())
            if joined or tool_names:
                seq += 1
                turns.append(
                    NormalizedTurn(
                        turn_id=f"CLD-T{seq:03d}",
                        source_tool="claude_code",
                        role="assistant",
                        text=joined[:800],
                        intent_category="ASSISTANT_ACTION",
                        tool_calls=tool_names,
                        touched_files=touched,
                        mentioned_techs=detect_mentioned_techs(joined + " " + " ".join(touched)),
                        timestamp=ts,
                    )
                )

    return detected_cwd, turns


def parse_codex_log(path: Path) -> tuple[str, list[NormalizedTurn]]:
    """Parse OpenAI Codex `rollout-*.jsonl.zst` (or `.jsonl`) transcripts."""
    records = read_jsonl_records(path)
    turns: list[NormalizedTurn] = []
    detected_cwd = ""
    seq = 0

    for rec in records:
        rec_type = str(rec.get("type", ""))
        ts = str(rec.get("timestamp", ""))
        payload = rec.get("payload")
        if not isinstance(payload, dict):
            continue

        if rec_type in ("session_meta", "turn_context") and not detected_cwd:
            cwd_val = payload.get("cwd")
            if isinstance(cwd_val, str) and cwd_val:
                detected_cwd = cwd_val

        if rec_type == "response_item":
            role = str(payload.get("role", ""))
            ptype = str(payload.get("type", ""))

            if role == "user":
                content = payload.get("content") or []
                texts: list[str] = []
                if isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, dict) and blk.get("type") in ("input_text", "text"):
                            txt = str(blk.get("text", ""))
                            # Skip automatic environment context wrappers injected by Codex CLI/VSCode
                            if "<environment_context>" in txt or "<permissions instructions>" in txt:
                                continue
                            texts.append(txt)
                joined = redact_sensitive_text("\n".join(t for t in texts if t).strip())
                if joined:
                    seq += 1
                    turns.append(_build_user_turn(f"CDX-T{seq:03d}", "codex", joined, ts))
            elif role == "assistant":
                content = payload.get("content") or []
                texts = []
                if isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, dict) and blk.get("type") in ("output_text", "text"):
                            texts.append(str(blk.get("text", "")))
                joined = redact_sensitive_text("\n".join(t for t in texts if t).strip())
                if joined:
                    seq += 1
                    turns.append(
                        NormalizedTurn(
                            turn_id=f"CDX-T{seq:03d}",
                            source_tool="codex",
                            role="assistant",
                            text=joined[:800],
                            intent_category="ASSISTANT_ACTION",
                            mentioned_techs=detect_mentioned_techs(joined),
                            timestamp=ts,
                        )
                    )
            elif ptype in ("custom_tool_call", "function_call", "local_shell_call"):
                tname = str(payload.get("name") or payload.get("call_id") or ptype)
                args_str = redact_sensitive_text(str(payload.get("arguments") or payload.get("input") or ""))
                seq += 1
                turns.append(
                    NormalizedTurn(
                        turn_id=f"CDX-T{seq:03d}",
                        source_tool="codex",
                        role="assistant",
                        text=f"[ToolCall] {tname}",
                        intent_category="ASSISTANT_ACTION",
                        tool_calls=[tname],
                        mentioned_techs=detect_mentioned_techs(args_str),
                        timestamp=ts,
                    )
                )

    return detected_cwd, turns


def parse_deepseek_harness_log(path: Path) -> tuple[str, list[NormalizedTurn]]:
    """Parse DeepSeek Harness `session.v4.jsonl.zstd` (or `.jsonl`) transcripts."""
    records = read_jsonl_records(path)
    turns: list[NormalizedTurn] = []
    detected_cwd = ""
    seq = 0
    seen_user_texts: set[str] = set()

    # Fallback cwd from parent folder name `--D-~8F6F...--`
    if path.parent.parent.name.startswith("--"):
        detected_cwd = decode_dsh_workspace_dirname(path.parent.parent.name)

    for rec in records:
        rec_type = str(rec.get("type", ""))
        if rec_type == "session":
            if isinstance(rec.get("cwd"), str) and rec["cwd"]:
                detected_cwd = rec["cwd"]
            continue

        data = rec.get("data")
        if not isinstance(data, dict):
            continue
        ts = str(rec.get("time", ""))

        if rec_type == "user/message":
            raw_msg = data.get("text") or data.get("content") or data.get("message") or ""
            if isinstance(raw_msg, dict):
                raw_msg = raw_msg.get("content") or raw_msg.get("text") or ""
            if isinstance(raw_msg, list):
                raw_msg = "\n".join(
                    str(b.get("text", "")) for b in raw_msg if isinstance(b, dict)
                )
            clean_txt = redact_sensitive_text(str(raw_msg).strip())
            if clean_txt and clean_txt not in seen_user_texts:
                seen_user_texts.add(clean_txt)
                seq += 1
                turns.append(_build_user_turn(f"DSH-T{seq:03d}", "deepseek_harness", clean_txt, ts))
        elif rec_type == "agent/inbox/spliced":
            inserted = data.get("inserted") or []
            if isinstance(inserted, list):
                for item in inserted:
                    if not isinstance(item, dict):
                        continue
                    src = item.get("source") or {}
                    if isinstance(src, dict) and src.get("kind") != "user":
                        continue
                    if item.get("role") != "user":
                        continue
                    cnt = item.get("content") or []
                    texts: list[str] = []
                    if isinstance(cnt, str):
                        texts.append(cnt)
                    elif isinstance(cnt, list):
                        for blk in cnt:
                            if isinstance(blk, dict) and blk.get("type") == "text":
                                texts.append(str(blk.get("text", "")))
                    clean_txt = redact_sensitive_text("\n".join(t for t in texts if t).strip())
                    if clean_txt and clean_txt not in seen_user_texts:
                        seen_user_texts.add(clean_txt)
                        seq += 1
                        turns.append(_build_user_turn(f"DSH-T{seq:03d}", "deepseek_harness", clean_txt, ts))
        elif rec_type == "assistant/message":
            msg = data.get("message") or {}
            txt = ""
            if isinstance(msg, dict):
                cnt = msg.get("content")
                if isinstance(cnt, str):
                    txt = cnt
                elif isinstance(cnt, list):
                    txt = "\n".join(
                        str(b.get("text", "")) for b in cnt if isinstance(b, dict) and b.get("type") == "text"
                    )
            elif isinstance(msg, str):
                txt = msg
            clean_txt = redact_sensitive_text(txt.strip())
            if clean_txt:
                seq += 1
                turns.append(
                    NormalizedTurn(
                        turn_id=f"DSH-T{seq:03d}",
                        source_tool="deepseek_harness",
                        role="assistant",
                        text=clean_txt[:800],
                        intent_category="ASSISTANT_ACTION",
                        mentioned_techs=detect_mentioned_techs(clean_txt),
                        timestamp=ts,
                    )
                )
        elif rec_type == "tool/call":
            tname = str(data.get("name", "tool"))
            args_raw = redact_sensitive_text(str(data.get("arguments", "")))
            seq += 1
            turns.append(
                NormalizedTurn(
                    turn_id=f"DSH-T{seq:03d}",
                    source_tool="deepseek_harness",
                    role="assistant",
                    text=f"[ToolCall] {tname}",
                    intent_category="ASSISTANT_ACTION",
                    tool_calls=[tname],
                    mentioned_techs=detect_mentioned_techs(args_raw),
                    timestamp=ts,
                )
            )

    return detected_cwd, turns


def parse_continue_or_markdown_log(path: Path) -> tuple[str, list[NormalizedTurn]]:
    """Parse Continue `.json` session files or Markdown exported chat transcripts."""
    turns: list[NormalizedTurn] = []
    seq = 0
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        history = obj.get("history") or obj.get("messages") or []
        cwd = str(obj.get("workspaceDirectory") or "")
        for item in history:
            if not isinstance(item, dict):
                continue
            msg = item.get("message") if isinstance(item.get("message"), dict) else item
            role = str(msg.get("role", ""))
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
            clean = redact_sensitive_text(str(content).strip())
            if role in ("user", "assistant") and clean:
                seq += 1
                turns.append(
                    NormalizedTurn(
                        turn_id=f"CNT-T{seq:03d}",
                        source_tool="continue",
                        role="user" if role == "user" else "assistant",
                        text=clean[:1500],
                        intent_category=classify_user_turn_intent(clean) if role == "user" else "ASSISTANT_ACTION",
                        mentioned_techs=detect_mentioned_techs(clean),
                    )
                )
        return cwd, turns

    # Markdown chat export fallback (`### User` / `### Assistant`)
    raw_md = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"(?m)^#{1,3}\s*(User|Human|Assistant|AI|Model)\b.*$", raw_md, flags=re.IGNORECASE)
    for idx in range(1, len(blocks) - 1, 2):
        header = blocks[idx].lower()
        body = redact_sensitive_text(blocks[idx + 1].strip())
        if not body:
            continue
        is_user = header in ("user", "human")
        seq += 1
        turns.append(
            NormalizedTurn(
                turn_id=f"GEN-T{seq:03d}",
                source_tool="generic",
                role="user" if is_user else "assistant",
                text=body[:1500],
                intent_category=classify_user_turn_intent(body) if is_user else "ASSISTANT_ACTION",
                mentioned_techs=detect_mentioned_techs(body),
            )
        )
    return "", turns


def parse_any_agent_log(path: Path) -> tuple[str, str, list[NormalizedTurn]]:
    """Auto-detect log format among Antigravity, Claude Code, Codex, DeepSeek Harness, and Continue/MD."""
    lower_name = path.name.lower()
    full_lower = str(path).lower()

    if lower_name.endswith(".md"):
        cwd, turns = parse_continue_or_markdown_log(path)
        return "generic", cwd, turns

    if lower_name.endswith(".json") and not lower_name.endswith(".jsonl"):
        cwd, turns = parse_continue_or_markdown_log(path)
        return "continue", cwd, turns

    if "antigravity" in full_lower or lower_name == "transcript.jsonl":
        records = read_jsonl_records(path, max_records=5)
        if records and ("step_index" in records[0] or records[0].get("source") in ("USER_EXPLICIT", "MODEL")):
            cwd, turns = parse_antigravity_log(path)
            return "antigravity", cwd, turns

    if lower_name.endswith(".zstd") or ".dsh" in full_lower or "session.v4" in lower_name:
        cwd, turns = parse_deepseek_harness_log(path)
        return "deepseek_harness", cwd, turns

    if lower_name.endswith(".zst") or ".codex" in full_lower or lower_name.startswith("rollout-"):
        cwd, turns = parse_codex_log(path)
        return "codex", cwd, turns

    # Probe first JSONL record to disambiguate
    records = read_jsonl_records(path, max_records=10)
    if records:
        first = records[0]
        if "step_index" in first or first.get("source") in ("USER_EXPLICIT", "MODEL"):
            cwd, turns = parse_antigravity_log(path)
            return "antigravity", cwd, turns
        if first.get("type") in ("session_meta", "response_item", "turn_context"):
            cwd, turns = parse_codex_log(path)
            return "codex", cwd, turns
        if first.get("type") in ("session", "permission/preset", "user/message", "agent/inbox/spliced"):
            cwd, turns = parse_deepseek_harness_log(path)
            return "deepseek_harness", cwd, turns

    cwd, turns = parse_claude_code_log(path)
    return "claude_code", cwd, turns


# ==================== Static Code Repository AST & Dependency Scanner ====================

SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build",
    ".idea", ".vscode", ".mypy_cache", ".pytest_cache", "runs",
}
CODE_EXT_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
    ".c": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".h": "c_header",
    ".hpp": "cpp_header",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".sh": "shell",
}


def _analyze_python_ast(source: str) -> tuple[list[str], list[str], list[str]]:
    imports: set[str] = set()
    classes: list[str] = []
    functions: list[str] = []
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module.split(".")[0])
            elif isinstance(node, ast.ClassDef):
                classes.append(node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(node.name)
    except SyntaxError:
        pass
    return sorted(imports), classes[:25], functions[:40]


def scan_code_repository(repo_dir: Path, max_files: int = 120) -> tuple[list[RepoFileSummary], list[str], list[str], int, int]:
    """Deterministically scan a source repository for AST structure, dependencies, tests, and tech stack."""
    if not repo_dir.exists() or not repo_dir.is_dir():
        return [], [], [], 0, 0

    file_summaries: list[RepoFileSummary] = []
    declared_deps: set[str] = set()
    corpus_chunks: list[str] = []
    total_lines = 0
    test_files = 0

    # Check dependency manifests
    req_txt = repo_dir / "requirements.txt"
    if req_txt.exists():
        raw_req = req_txt.read_text(encoding="utf-8", errors="replace")
        corpus_chunks.append(raw_req)
        for line in raw_req.splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                pkg = re.split(r"[><=~!;\[\s]", s)[0].strip()
                if pkg:
                    declared_deps.add(pkg)

    pkg_json = repo_dir / "package.json"
    if pkg_json.exists():
        try:
            pobj = json.loads(pkg_json.read_text(encoding="utf-8", errors="replace"))
            for section in ("dependencies", "devDependencies"):
                if isinstance(pobj.get(section), dict):
                    declared_deps.update(pobj[section].keys())
            corpus_chunks.append(" ".join(declared_deps))
        except Exception:
            pass

    scanned_count = 0
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for fname in sorted(files):
            if scanned_count >= max_files:
                break
            fpath = Path(root) / fname
            ext = fpath.suffix.lower()
            if ext not in CODE_EXT_MAP:
                continue
            try:
                if fpath.stat().st_size > 400_000:
                    continue
                src = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            scanned_count += 1
            rel = str(fpath.relative_to(repo_dir)).replace("\\", "/")
            line_cnt = len(src.splitlines())
            total_lines += line_cnt
            is_test = (
                "test" in fname.lower()
                or rel.startswith("tests/")
                or "unittest" in src
                or "pytest" in src
            )
            if is_test and ext == ".py" and ("test" in fname.lower() or rel.startswith("tests/")):
                test_files += 1

            imports: list[str] = []
            classes: list[str] = []
            functions: list[str] = []
            if ext == ".py":
                imports, classes, functions = _analyze_python_ast(src)
                corpus_chunks.append(" ".join(imports) + " " + rel)
                # Inspect key identifiers without raw string false positives from docs
                corpus_chunks.append(src[:4000])
            else:
                corpus_chunks.append(rel + " " + src[:2500])

            file_summaries.append(
                RepoFileSummary(
                    rel_path=rel,
                    language=CODE_EXT_MAP[ext],
                    lines=line_cnt,
                    imports=imports,
                    classes=classes,
                    functions=functions,
                    is_test=is_test,
                )
            )

    detected_techs = detect_mentioned_techs("\n".join(corpus_chunks))
    return file_summaries, sorted(declared_deps), detected_techs, total_lines, test_files


# ==================== Local 4-Tool Discovery & Bundle Harvester ====================

def discover_local_agent_sessions(home_dir: Path | None = None, max_per_tool: int = 12) -> list[dict[str, Any]]:
    """Discover local sessions across Antigravity, Claude Code, OpenAI Codex, and DeepSeek Harness."""
    home = home_dir or Path.home()
    discovered: list[dict[str, Any]] = []

    def _safe_mtime_iso(p: Path) -> str:
        try:
            return datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat()
        except OSError:
            return ""

    # 1. Antigravity
    agy_brain = home / ".gemini" / "antigravity" / "brain"
    if agy_brain.exists():
        try:
            files = sorted(
                agy_brain.glob("*/.system_generated/logs/transcript.jsonl"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:max_per_tool]
            for f in files:
                cwd = ""
                readable = False
                try:
                    cwd, _ = parse_antigravity_log(f)
                    readable = True
                except PermissionError:
                    cwd = "(受当前沙箱只读边界保护，本机终端直接运行可读取)"
                except Exception:
                    pass
                discovered.append(
                    {
                        "tool": "antigravity",
                        "session_id": f.parent.parent.parent.name,
                        "log_path": str(f),
                        "workspace_cwd": cwd,
                        "size_bytes": f.stat().st_size if f.exists() else 0,
                        "updated_at": _safe_mtime_iso(f),
                        "readable": readable,
                    }
                )
        except OSError:
            pass

    # 2. Claude Code (~/.claude/projects and optional D:\Claude\.claude\projects on default host scan)
    claude_roots = [home / ".claude" / "projects"]
    if home_dir is None:
        claude_roots.append(Path(r"D:\Claude\.claude\projects"))
    seen_claude: set[str] = set()
    for croot in claude_roots:
        if not croot.exists():
            continue
        try:
            files = sorted(
                croot.rglob("*.jsonl"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:max_per_tool]
            for f in files:
                if str(f) in seen_claude:
                    continue
                seen_claude.add(str(f))
                cwd = f.parent.name
                readable = False
                try:
                    parsed_cwd, _ = parse_claude_code_log(f)
                    if parsed_cwd:
                        cwd = parsed_cwd
                    readable = True
                except PermissionError:
                    pass
                except Exception:
                    pass
                discovered.append(
                    {
                        "tool": "claude_code",
                        "session_id": f.stem,
                        "log_path": str(f),
                        "workspace_cwd": cwd,
                        "size_bytes": f.stat().st_size,
                        "updated_at": _safe_mtime_iso(f),
                        "readable": readable,
                    }
                )
        except OSError:
            pass

    # 3. OpenAI Codex (~/.codex/sessions/**/*.jsonl.zst or *.jsonl)
    codex_dir = home / ".codex" / "sessions"
    if codex_dir.exists():
        try:
            files = sorted(
                [p for p in codex_dir.rglob("*") if p.is_file() and p.name.endswith((".zst", ".jsonl"))],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:max_per_tool]
            for f in files:
                cwd = ""
                readable = False
                try:
                    recs = read_jsonl_records(f, max_records=6)
                    for r in recs:
                        pl = r.get("payload") or {}
                        if isinstance(pl, dict) and pl.get("cwd"):
                            cwd = str(pl["cwd"])
                            break
                    readable = True
                except PermissionError:
                    pass
                except Exception:
                    pass
                discovered.append(
                    {
                        "tool": "codex",
                        "session_id": f.stem.replace(".jsonl", ""),
                        "log_path": str(f),
                        "workspace_cwd": cwd,
                        "size_bytes": f.stat().st_size,
                        "updated_at": _safe_mtime_iso(f),
                        "readable": readable,
                    }
                )
        except OSError:
            pass

    # 4. DeepSeek Harness (~/.dsh/sessions/**/session.v4.jsonl.zstd or *.jsonl)
    dsh_dir = home / ".dsh" / "sessions"
    if dsh_dir.exists():
        try:
            files = sorted(
                [p for p in dsh_dir.rglob("*") if p.is_file() and p.name.endswith((".zstd", ".jsonl"))],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:max_per_tool]
            for f in files:
                cwd = decode_dsh_workspace_dirname(f.parent.parent.name)
                readable = False
                try:
                    recs = read_jsonl_records(f, max_records=3)
                    if recs and isinstance(recs[0].get("cwd"), str):
                        cwd = recs[0]["cwd"]
                    readable = True
                except PermissionError:
                    pass
                except Exception:
                    pass
                discovered.append(
                    {
                        "tool": "deepseek_harness",
                        "session_id": f.parent.name,
                        "log_path": str(f),
                        "workspace_cwd": cwd,
                        "size_bytes": f.stat().st_size,
                        "updated_at": _safe_mtime_iso(f),
                        "readable": readable,
                    }
                )
        except OSError:
            pass

    return discovered


def _format_workspace_display_name(raw_path: str) -> str:
    """Turn a full Windows/POSIX path into a clean 1-2 segment workspace title."""
    cleaned = raw_path.strip().rstrip("\\/")
    if not cleaned or cleaned.startswith("("):
        return ""
    if "deepseek-harness-default-workspace" in cleaned.lower():
        return "DeepSeek Harness 默认工作区"
    parts = [p for p in re.split(r"[\\/]+", cleaned) if p and not p.endswith(":")]
    if not parts:
        return cleaned
    if len(parts) >= 2:
        return f"{parts[-2]} / {parts[-1]}"
    return parts[-1]


def discover_local_workspaces(home_dir: Path | None = None, max_per_tool: int = 20) -> list[dict[str, Any]]:
    """Aggregate local sessions across all 4 AI coding tools into distinct Project Workspaces."""
    sessions = discover_local_agent_sessions(home_dir=home_dir, max_per_tool=max_per_tool)
    grouped: dict[str, dict[str, Any]] = {}

    for s in sessions:
        raw_cwd = str(s.get("workspace_cwd") or "").strip()
        has_valid_path = bool(raw_cwd) and not raw_cwd.startswith("(") and (":" in raw_cwd or raw_cwd.startswith("/"))

        if has_valid_path:
            norm_key = raw_cwd.replace("\\", "/").rstrip("/").lower()
            disp_name = _format_workspace_display_name(raw_cwd)
            repo_exists = False
            try:
                repo_exists = Path(raw_cwd).exists() and Path(raw_cwd).is_dir()
            except OSError:
                repo_exists = False
        else:
            # Group unreadable or unassigned sessions by tool + short session id
            sid = str(s.get("session_id") or "session")
            if not s.get("readable"):
                # Still surface discovered workspace folders (e.g. DSH decoded paths) or tool buckets
                norm_key = f"unreadable::{s['tool']}::{sid[:12]}"
            else:
                norm_key = f"session::{s['tool']}::{sid}"
            disp_name = f"{s['tool']} · {sid[:12]}"
            repo_exists = False

        if norm_key not in grouped:
            safe_pid = "WS-" + sanitize_filename_slug(disp_name or norm_key, "local")
            grouped[norm_key] = {
                "workspace_key": norm_key,
                "project_id": safe_pid,
                "project_name": disp_name or "未命名工作区",
                "workspace_path": raw_cwd if has_valid_path else "",
                "tools": [],
                "session_count": 0,
                "readable_log_paths": [],
                "all_log_paths": [],
                "total_log_bytes": 0,
                "updated_at": s.get("updated_at") or "",
                "repo_exists": repo_exists,
                "readable": False,
            }

        entry = grouped[norm_key]
        if s["tool"] not in entry["tools"]:
            entry["tools"].append(s["tool"])
        entry["session_count"] += 1
        entry["all_log_paths"].append(s["log_path"])
        if s.get("readable"):
            entry["readable_log_paths"].append(s["log_path"])
            entry["readable"] = True
        entry["total_log_bytes"] += int(s.get("size_bytes") or 0)
        if str(s.get("updated_at") or "") > entry["updated_at"]:
            entry["updated_at"] = str(s.get("updated_at") or "")

    # Prioritize workspaces with real path / readable logs first, then most recently updated
    items = list(grouped.values())
    items.sort(
        key=lambda x: (
            1 if (x["readable"] or x["repo_exists"]) else 0,
            1 if x["workspace_path"] else 0,
            x["updated_at"],
        ),
        reverse=True,
    )
    return items[:24]


def harvest_project_bundle(
    project_name: str,
    log_paths: list[Path],
    repo_dir: Path | None = None,
    project_id: str = "LOCAL-HARVEST-01",
    description: str = "",
) -> ProjectBundle:
    """Build a normalized ProjectBundle from 1+ real agent session logs and an optional local repo directory."""
    all_turns: list[NormalizedTurn] = []
    tools_seen: list[str] = []
    inferred_cwd = ""

    for lp in log_paths:
        tool_name, cwd, turns = parse_any_agent_log(lp)
        if tool_name not in tools_seen:
            tools_seen.append(tool_name)
        if cwd and not inferred_cwd:
            inferred_cwd = cwd
        all_turns.extend(turns)

    target_repo = repo_dir
    if target_repo is None and inferred_cwd:
        candidate = Path(inferred_cwd)
        if candidate.exists() and candidate.is_dir():
            target_repo = candidate

    files, deps, techs, total_lines, test_cnt = (
        scan_code_repository(target_repo) if target_repo else ([], [], [], 0, 0)
    )
    if not tools_seen and target_repo is not None:
        tools_seen.append("local_ast_scan")

    # Keep all user turns (up to 300) + recent assistant action turns (up to 150) to keep JSON payloads nimble
    user_turns = [t for t in all_turns if t.role == "user"][:300]
    asst_turns = [t for t in all_turns if t.role != "user"][:150]
    compact_turns = user_turns + asst_turns

    return ProjectBundle(
        project_id=sanitize_filename_slug(project_id, "LOCAL-WS"),
        project_name=project_name,
        workspace_path=str(target_repo or inferred_cwd),
        source_tools=tools_seen,
        description=description or f"从 {', '.join(tools_seen)} 会话日志与代码目录自动提取的项目快照",
        files=files,
        declared_dependencies=deps,
        detected_techs=techs,
        total_code_lines=total_lines,
        test_file_count=test_cnt,
        turns=compact_turns,
    )


def is_meaningful_default_workspace(ws: dict[str, Any]) -> bool:
    """Heuristic filter picking real engineering folders by default (excluding bare user home root or empty sessions)."""
    if not (ws.get("readable") or ws.get("repo_exists")):
        return False
    wpath = str(ws.get("workspace_path") or "").replace("\\", "/").rstrip("/").lower()
    home_norm = str(Path.home()).replace("\\", "/").rstrip("/").lower()
    if wpath == home_norm:
        return False
    pname = str(ws.get("project_name") or "").lower()
    if pname.startswith("antigravity ·") and not wpath:
        return False
    return True


def build_portfolio_bundle(
    workspaces: list[dict[str, Any]],
    sample_resolver: Any = None,
    portfolio_name: str = "全量项目综合档案",
) -> ProjectBundle:
    """Aggregate multiple discovered local/sample projects into a unified multi-project portfolio bundle."""
    merged_files: list[RepoFileSummary] = []
    merged_deps: set[str] = set()
    merged_techs: list[str] = []
    merged_tools: list[str] = []
    merged_turns: list[NormalizedTurn] = []
    sub_projects: list[dict[str, Any]] = []
    total_lines = 0
    total_tests = 0

    for idx, ws in enumerate(workspaces[:14], start=1):
        try:
            if ws.get("kind") == "sample" and sample_resolver is not None:
                sub = sample_resolver(ws["project_id"])
            else:
                lpaths = [Path(p) for p in (ws.get("readable_log_paths") or []) if Path(p).exists()][:4]
                rpath_str = str(ws.get("workspace_path") or "").strip()
                rdir = Path(rpath_str) if (rpath_str and Path(rpath_str).exists() and Path(rpath_str).is_dir()) else None
                # Skip scanning bare user home directory as a code repo
                if rdir and rdir.resolve() == Path.home().resolve():
                    rdir = None
                if not lpaths and rdir is None:
                    continue
                files, deps, techs, lines, tcnt = scan_code_repository(rdir, max_files=40) if rdir else ([], [], [], 0, 0)
                turns: list[NormalizedTurn] = []
                t_seen: list[str] = list(ws.get("tools") or [])
                for lp in lpaths:
                    tname, _cwd, pturns = parse_any_agent_log(lp)
                    if tname not in t_seen:
                        t_seen.append(tname)
                    turns.extend(pturns)
                u_t = [t for t in turns if t.role == "user"][:60]
                a_t = [t for t in turns if t.role != "user"][:30]
                sub = ProjectBundle(
                    project_id=str(ws.get("project_id") or f"SUB-{idx:02d}"),
                    project_name=str(ws.get("project_name") or f"项目{idx}"),
                    workspace_path=rpath_str,
                    source_tools=t_seen,
                    files=files,
                    declared_dependencies=deps,
                    detected_techs=techs,
                    total_code_lines=lines,
                    test_file_count=tcnt,
                    turns=u_t + a_t,
                )
        except Exception:
            continue

        u_turns = [t for t in sub.turns if t.role == "user"]
        if sub.total_code_lines == 0 and len(u_turns) == 0:
            continue

        arch_cnt = sum(1 for t in u_turns if classify_user_turn_intent(t.text) == "ARCHITECTURAL_DECISION")
        dbg_cnt = sum(1 for t in u_turns if classify_user_turn_intent(t.text) == "DEBUG_REVIEW")

        # Tag sub-project summary
        sub_techs = list(sub.detected_techs)
        for ut in u_turns:
            for mt in detect_mentioned_techs(ut.text):
                if mt not in sub_techs and mt in sub.detected_techs:
                    sub_techs.append(mt)

        sub_projects.append(
            {
                "project_id": sub.project_id,
                "project_name": sub.project_name,
                "workspace_path": sub.workspace_path,
                "tools": sub.source_tools,
                "total_code_lines": sub.total_code_lines,
                "file_count": len(sub.files),
                "test_file_count": sub.test_file_count,
                "user_turn_count": len(u_turns),
                "active_decision_turns": arch_cnt + dbg_cnt,
                "detected_techs": sub_techs[:8],
            }
        )

        for t in sub.source_tools:
            if t not in merged_tools:
                merged_tools.append(t)
        for tech in sub.detected_techs:
            if tech not in merged_techs:
                merged_techs.append(tech)
        merged_deps.update(sub.declared_dependencies)
        total_lines += sub.total_code_lines
        total_tests += sub.test_file_count

        for f in sub.files[:25]:
            prefixed = f.model_copy(update={"rel_path": f"[{sub.project_name}]/{f.rel_path}"})
            merged_files.append(prefixed)

        for trn in sub.turns[:50]:
            tagged_trn = trn.model_copy(
                update={
                    "turn_id": f"{sub.project_name[:10]}:{trn.turn_id}",
                }
            )
            merged_turns.append(tagged_trn)

    # Sort sub_projects by engineering substance (code lines + active decision turns)
    sub_projects.sort(
        key=lambda sp: (sp["active_decision_turns"] * 120 + min(sp["total_code_lines"], 4000)),
        reverse=True,
    )

    return ProjectBundle(
        project_id="PORTFOLIO-ALL",
        project_name=f"{portfolio_name}（共 {len(sub_projects)} 个项目）",
        workspace_path="跨项目综合工作区",
        source_tools=merged_tools,
        description=f"聚合本机 {len(sub_projects)} 个 AI 编程项目的代码 AST 与交互轨迹综合档案",
        files=merged_files[:160],
        declared_dependencies=sorted(merged_deps),
        detected_techs=merged_techs,
        total_code_lines=total_lines,
        test_file_count=total_tests,
        turns=merged_turns[:350],
        is_portfolio=True,
        sub_projects=sub_projects,
    )
