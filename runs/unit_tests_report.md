# VibeResume 智能体独立任务单项测试报告

- **独立任务实测覆盖数 / 系统智能体总数**：`4 / 4` (100%)
- **单测通过数 / 实测总数**：`4 / 4`

| 单测编号 | 智能体名称 | 任务标题 | 判定结果 | LLM Token | 工具调用 |
| :--- | :--- | :--- | :---: | ---: | ---: |
| `UT-FORENSICS-01` | `ForensicsAgent` | 项目代码AST+跨工具日志取证与注水/代劳三维甄别单测 | **PASS** | 1615 | 2 |
| `UT-JOBMATCH-01` | `JobMatchAgent` | 表面泡沫vs真实能力双轨岗位匹配、方向纠偏与双图生成单测 | **PASS** | 1965 | 3 |
| `UT-COACH-01` | `CoachAgent` | 急面时间预算约束下的防追问质询与微实验补全精算单测 | **PASS** | 2678 | 3 |
| `UT-RESUME-01` | `ResumeAgent` | 受证据约束的反注水简历撰写与 HTML/DOCX/PDF 三格式美观导出单测 | **PASS** | 2462 | 4 |

## 逐项核验明细

### UT-FORENSICS-01 · ForensicsAgent（项目代码AST+跨工具日志取证与注水/代劳三维甄别单测）
- **[PASS] 实证技术归属分级 (VERIFIED_CORE / AI_DELEGATED 区分)**：核心实证项 7 个 (Python, Pydantic / Schema Validation, HTTPX / REST API Client, Multi-Agent Orchestration)，AI代劳项 4 个 (SQLite / SQL Database, Asyncio / Concurrency, HTML/CSS/JS Interactive UI, HTTP Server / Web Backend)。
- **[PASS] 代码静态扫描与交互日志双重证据绑定 (E-CODE & E-LOG)**：绑定证据编号：['E-CODE001', 'E-LOG002']
- **[PASS] 注水/代劳夸大自述证伪判定**：输出自述核查结果：['VERIFIED', 'VERIFIED', 'FABRICATED_DEBUNKED', 'FABRICATED_DEBUNKED']

### UT-JOBMATCH-01 · JobMatchAgent（表面泡沫vs真实能力双轨岗位匹配、方向纠偏与双图生成单测）
- **[PASS] 表面匹配度 vs 真实实证匹配度双轨精算**：评估 6 类岗位；推荐主攻：AI Agent 应用开发工程师（校招/实习）
- **[PASS] 双可视化图表物理文件生成 (柱状对比图 + 六维雷达图)**：bar=ut_proj-rag-vibe_job_match.png, radar=ut_proj-rag-vibe_capability_radar.png
- **[PASS] 缺失硬门槛时的选岗方向校准触发 (Pivot Check)**：llm_algorithm 实证分=34.0%, pivot=True -> ai_agent_engineer

### UT-COACH-01 · CoachAgent（急面时间预算约束下的防追问质询与微实验补全精算单测）
- **[PASS] 微实验总学时确定性精确对齐且不超预算**：模式=SPRINT_TRIAGE，计划总耗时=3.0h <= 可用预算=4.0h
- **[PASS] 高危面试追问题与诚实应答边界覆盖**：生成 4 道面试深挖题与 2 项动手微实验。
- **[PASS] 前端弱化/排除约束遵守核验**：未排入任何前端视觉实验

### UT-RESUME-01 · ResumeAgent（受证据约束的反注水简历撰写与 HTML/DOCX/PDF 三格式美观导出单测）
- **[PASS] 6项确定性反注水真实性门禁全通过**：全部 6 项诚信门禁通过
- **[PASS] 当前可投递条目与解锁储备条目分层及证据绑定**：当前诚实投递条目 4 条，微实验解锁储备条目 4 条。
- **[PASS] 美观简历三格式物理文件落盘核验 (HTML + DOCX + PDF)**：html=ut_proj-agent-hub_v1_resume.html, docx=ut_proj-agent-hub_v1_resume.docx, pdf=ut_proj-agent-hub_v1_resume.pdf
