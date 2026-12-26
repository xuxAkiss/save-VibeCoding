"""Generate authentic 4-tool sample log fixtures (.jsonl, .jsonl.zst, .v4.jsonl.zstd) in data/log_fixtures/."""

from __future__ import annotations

import json
from compression import zstd
from pathlib import Path


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data" / "log_fixtures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Antigravity transcript.jsonl fixture for PROJ-AGENT-HUB
    agy_rows = [
        {
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "status": "DONE",
            "created_at": "2026-12-10T09:00:00Z",
            "content": (
                "<USER_REQUEST>\n"
                "我们要设计 CampusFlow 多智能体课程实验评审台：用 Pydantic 定义严格的 ReviewRubric 和证据链 DAG 节点，"
                "system_prompt 必须强制输出 response_format json_object 结构化输出，"
                "并且注意本机开了 HTTP 代理，HTTPX 客户端连接本地服务必须配置 trust_env=False 避免超时。\n"
                "</USER_REQUEST>\n<ADDITIONAL_METADATA>\nActive Workspaces:\n- D:/projects/campusflow-agent-hub\n</ADDITIONAL_METADATA>"
            ),
        },
        {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-10T09:00:12Z",
            "model": "gemini-4-carbon-high",
            "tool_calls": [
                {"name": "write_file", "args": {"Path": "D:/projects/campusflow-agent-hub/src/schemas.py"}},
                {"name": "write_file", "args": {"Path": "D:/projects/campusflow-agent-hub/src/llm_gateway.py"}},
            ],
            "content": "已按你的架构要求实现 Pydantic Schema 与 trust_env=False 的 HTTPX 客户端。",
        },
        {
            "step_index": 2,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "status": "DONE",
            "created_at": "2026-12-10T09:20:00Z",
            "content": (
                "<USER_REQUEST>\n"
                "动态调度状态机 ReviewStateMachine 这里当两个智能体评分分歧超过 15 分时必须触发回跳复核，"
                "另外请用 unittest 补一个离线单测验证冲突重审闭环和 JSON 解析异常兜底。\n"
                "</USER_REQUEST>"
            ),
        },
        {
            "step_index": 3,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-10T09:21:00Z",
            "model": "gemini-4-carbon-high",
            "tool_calls": [
                {"name": "write_file", "args": {"Path": "D:/projects/campusflow-agent-hub/src/orchestrator.py"}},
                {"name": "write_file", "args": {"Path": "D:/projects/campusflow-agent-hub/tests/test_orchestrator.py"}},
            ],
            "content": "已更新多智能体证据 DAG 编排器与 unittest 回归测试。",
        },
    ]
    (out_dir / "antigravity_campusflow.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in agy_rows) + "\n",
        encoding="utf-8",
    )

    # 2. OpenAI Codex rollout-*.jsonl.zst compressed fixture for PROJ-AGENT-HUB (Vibe delegation turns!)
    codex_rows = [
        {
            "timestamp": "2026-12-11T14:00:00Z",
            "ordinal": 0,
            "type": "session_meta",
            "payload": {
                "session_id": "codex-campusflow-01",
                "cwd": "D:/projects/campusflow-agent-hub",
                "source": "vscode",
            },
        },
        {
            "timestamp": "2026-12-11T14:01:00Z",
            "ordinal": 1,
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "帮我直接写一个完整的好看前端看板页面和后台历史存储就行，全部帮我写好，不用问我直接写。",
                    }
                ],
            },
        },
        {
            "timestamp": "2026-12-11T14:02:00Z",
            "ordinal": 2,
            "type": "response_item",
            "payload": {
                "type": "custom_tool_call",
                "name": "apply_patch",
                "input": "Created sqlite3 WAL storage_sqlite.py, ThreadingHTTPServer web_dashboard.py with threading.Lock, and HTML/CSS/JS fetch UI.",
            },
        },
        {
            "timestamp": "2026-12-11T14:02:20Z",
            "ordinal": 3,
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "我已自动为你引入 SQLite WAL 持久化、多线程锁并发服务端及原生 HTML/JS 可视化看板。",
                    }
                ],
            },
        },
    ]
    codex_jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in codex_rows) + "\n"
    (out_dir / "codex_campusflow.jsonl.zst").write_bytes(zstd.compress(codex_jsonl.encode("utf-8")))

    # 3. Claude Code .jsonl fixture for PROJ-RAG-VIBE
    claude_rows = [
        {
            "type": "user",
            "cwd": "D:/projects/docpulse-rag",
            "timestamp": "2026-12-08T10:00:00Z",
            "origin": {"kind": "human"},
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "我要设计学术问答的提示词架构和命令行工具：用 Typer 设计 ask 和 export 两个子命令，用 Pydantic 校验引文模型，通过 HTTPX 调用大模型接口并强制 response_format json_object 输出 answer、paper_id、page_num 字段。",
                    }
                ],
            },
        },
        {
            "type": "assistant",
            "cwd": "D:/projects/docpulse-rag",
            "timestamp": "2026-12-08T10:01:00Z",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "name": "Write", "input": {"file_path": "cli_app.py"}},
                    {"type": "tool_use", "name": "Write", "input": {"file_path": "prompt_templates.py"}},
                    {"type": "text", "text": "已完成 Typer CLI 与 JSON 结构化学术引用提示词模块。"},
                ],
            },
        },
    ]
    (out_dir / "claude_docpulse.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in claude_rows) + "\n",
        encoding="utf-8",
    )

    # 4. DeepSeek Harness session.v4.jsonl.zstd compressed fixture for PROJ-RAG-VIBE
    dsh_rows = [
        {
            "type": "session",
            "version": 4,
            "id": "dsh-docpulse-01",
            "createdAt": 1765200000,
            "cwd": "D:/projects/docpulse-rag",
        },
        {
            "type": "agent/inbox/spliced",
            "seq": 1,
            "time": 1765200010,
            "data": {
                "target": "main",
                "start": 0,
                "inserted": [
                    {
                        "role": "user",
                        "source": {"kind": "user"},
                        "content": [
                            {
                                "type": "text",
                                "text": "帮我直接写一个完整的论文检索后端和导出PDF功能，你直接搞定就行。",
                            }
                        ],
                    }
                ],
            },
        },
        {
            "type": "tool/call",
            "seq": 2,
            "time": 1765200025,
            "data": {
                "callId": "c1",
                "name": "write_file",
                "arguments": "faiss numpy pandas rag_indexer.py http.server api_server.py reportlab pdf_exporter.py",
            },
        },
        {
            "type": "assistant/message",
            "seq": 3,
            "time": 1765200035,
            "data": {
                "turn": 1,
                "step": 1,
                "message": {
                    "content": "已自动为你生成 FAISS 向量检索、Pandas 切片处理、HTTP 接口服务及 ReportLab PDF 导出脚本。"
                },
            },
        },
    ]
    dsh_jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in dsh_rows) + "\n"
    (out_dir / "dsh_docpulse.v4.jsonl.zstd").write_bytes(zstd.compress(dsh_jsonl.encode("utf-8")))
    print(f"Generated 4 authentic log fixtures in {out_dir}")


if __name__ == "__main__":
    main()
