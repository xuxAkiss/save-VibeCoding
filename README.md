# VibeResume (`save-VibeCoding`)

**把你的 Vibe Coding 项目，变成经得起技术面试深挖的硬核简历。**

> 面向 AI 辅助编程（Claude Code / OpenAI Codex / Antigravity / DeepSeek Harness）开发者的**本地项目取证、岗位六维匹配可视化、微实验去泡沫与反注水简历多智能体协作系统**。

---

## 为什么做这个工具？

用 AI 编程工具搓项目很爽，但写简历和准备面试时往往会遇到三个扎心问题：

1. **不敢写 / 怕被问穿**：项目能跑通，但一部分模块是 AI 代写的；直接写进简历怕面试官追问底层细节当场露怯，完全不写又浪费了自己的架构设计与调试贡献。
2. **复制粘贴水分难辨**：平时经常把几十行实验要求、报错堆栈或网页原文直接粘给 AI，如果简单按对话字数统计贡献，会把“搬运题面”误判成“架构决策”。
3. **不知道投什么岗、差哪块短板**：电脑里攒了好几个课程实验和小项目，合在一起究竟更匹配 **AI Agent 应用开发**、**Python 后端**、**全栈产品** 还是 **数据工程**？缺的知识点该怎么在几天内快速补齐？

**VibeResume** 通过 **本地只读日志与代码 AST 取证 + 4 个正交智能体动态群聊对质 + 1v1 微实验伴学闭环**，帮你理清自己在每个项目里的真实作用，补齐 AI 代写盲区，并导出格式规范的 **HTML / Word (`.docx`) / 原生中文 `.pdf`** 简历。

---

## 1 分钟快速体验（支持 Windows / macOS / Linux）

### 环境要求
- **Python `3.10 ~ 3.14`** 均可运行：
  - Python `3.10 ~ 3.13` 会自动通过 `requirements.txt` 安装 `zstandard` 解压 `.zst` / `.zstd` 会话日志；
  - Python `3.14+` 直接调用标准库内置的 `compression.zstd`，无需额外编译扩展。
- **零密钥也可先行体验**：即使暂未配置大模型 API Key，启动后也能**纯离线完成本机 AI 工具项目扫描、跨项目合并画像、Prompt 复制粘贴水分剥离、六维能力雷达图、外部招聘 JD 粘贴解析与 27 项技能缺口矩阵诊断**；配置 API Key 后即可开启多智能体群聊生成简历与 1v1 AI 伴学室。

### Step 1：克隆仓库并安装依赖

**Windows (PowerShell)：**
```powershell
git clone https://github.com/xuxAkiss/save-VibeCoding.git
cd save-VibeCoding
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux：**
```bash
git clone https://github.com/xuxAkiss/save-VibeCoding.git
cd save-VibeCoding
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2：配置大模型 API Key（任选其一）

将根目录的 `.env.example` 复制为 `.env`：
```powershell
# Windows PowerShell
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

打开 `.env`，按你手头可用的接口任选一种填入密钥：

#### 方案 A：华东师范大学 ECNU AI 接口（本校同学推荐）
```ini
DEEPSEEK_API_KEY=填入你在 chat.ecnu.edu.cn 申请的 API Key
DEEPSEEK_BASE_URL=https://chat.ecnu.edu.cn/open/api/v1
DEEPSEEK_MODEL=ecnu-max
DEEPSEEK_TEMPERATURE=0.2
```
> 也可将 `DEEPSEEK_MODEL` 改为 `ecnu-plus`（响应更快、并发额度更高）。

#### 方案 B：DeepSeek 官方 API
```ini
DEEPSEEK_API_KEY=sk-填入你的DeepSeek官方密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_TEMPERATURE=0.2
```

#### 方案 C：阿里云百炼 / 硅基流动 / 任意 OpenAI 兼容接口
只需将 `DEEPSEEK_BASE_URL` 与 `DEEPSEEK_MODEL` 替换为对应平台的 OpenAI 兼容地址与模型名（需支持 `json_object` 输出，如 `qwen-plus`、`deepseek-ai/DeepSeek-V3` 等）。

### Step 3：启动本地可视化工作台

```bash
python cli.py serve --port 8010
```

浏览器打开 **`http://127.0.0.1:8010`** 即可开始体验！

---

## 同学体验指南：5 步玩转六大视图

1. **查看跨项目综合家底（左侧置顶 `全量项目综合档案`）**
   - 启动后自动扫描你电脑上 **Claude Code** (`~/.claude`)、**OpenAI Codex** (`~/.codex`)、**DeepSeek Harness** (`~/.dsh`)、**Antigravity** (`~/.gemini/antigravity`) 的历史会话与关联代码目录。
   - 点击 **`[筛选]`** 可自由勾选要合并分析的本地项目（若本机暂未安装上述工具，也可直接勾选内置的 4 个仿真项目体验全流程）。
   - 在 **「项目画像与六维图」** 中切换至 **「Prompt 实证审计」** 标签页，可直观看到哪些指令被识别为真实架构约束、哪些超长指令（`>320` 字或含老师实验要求/会话转贴）被自动打上 `转贴上下文 (已降权)` 标签。
2. **填入个人信息 & 免爬虫粘贴真实招聘 JD（右上角 `求职信息 / 粘贴 JD`）**
   - 在右侧抽屉填入**你自己的姓名、意向城市、学校专业与届别**。
   - 支持直接从 **BOSS直聘 / 牛客网 / 企业招聘官网** 复制任意岗位的职位描述粘贴进来，无需任何爬虫即可实时提取必会技能门槛、硬性缺口并刷新六维能力雷达图。
3. **围观玻璃盒多智能体群聊与红绿 Diff 对质（`多智能体群聊协作`）**
   - 点击右上角 **`发起群聊生成简历`**，系统以 NDJSON 逐帧流式展示 4 个智能体的分工、L1/L2 动态路由横幅与顶部 5 节点黑板状态条。
   - 底部预设了 **5 个典型场景一键注入按钮**（如尝试吹嘘“十万 QPS Redis 分布式锁 + 前端 100% 纯手写”），可亲眼看到简历初稿 `v1` 被取证官与教练联合拦截打回、修订为诚实版 `v2` 的**左右分栏红绿 Diff 对质卡**；点击任意 `[E-*]` / `[C-*]` 芯片即可悬浮查看底层源码或对话原文证据。
4. **动手补齐盲区 & 1v1 苏格拉底伴学（`能力补全与微实验` + `微实验 AI 伴学室`）**
   - 覆盖 C/C++ `perf`/`Valgrind` 性能剖析、并发/SQLite 事务、Python 后端契约测试、RAG/多智能体等 **27 项微实验方块矩阵**。
   - 点击任意缺口方块即可展开实验步骤，或点击 **「跳入 AI 伴学室跟练」** 自动携带定制提示词进入独立聊天室，由 AI 伴学导师结合你的项目代码分步拆解原理、出题检验；掌握核验通过后，**你的六维雷达图与正式简历将同步实时解锁升级**。
5. **导出三格式简历 & 五要素证据溯源（`简历成品与证据溯源`）**
   - 一键切换 **「纯净投递稿」**（A4 排版）与 **「证据透视图」**，直接下载 `.html`、`.docx`（Word 可二次编辑）、`.pdf`（原生中文排版）三种格式文件。
   - 右侧溯源面板支持从任意最终简历条目反向展开「事实/推断/推测标签、递归上游产物依赖链、关联群聊发言、门禁拦截记录与未决不确定性」。

---

## 上台汇报答辩 / 全新空白电脑演示指南

如果你需要在**教室答辩讲台电脑**或**未安装过 Claude Code / Codex / DeepSeek Harness 的全新环境**上现场汇报演示：

1. **全新空白虚拟环境已实测通过**：项目在全新 `Python 3.13` / `Python 3.14` 空白 `venv` 下仅需 `pip install -r requirements.txt` 即可完整运行（含 `zstandard` 二进制解压、`Matplotlib` 中文图表与 `ReportLab` / `python-docx` 中文简历导出）。
2. **讲台零本地日志时的现场导入演示（左侧栏 `+ 导入`）**：
   - 即使讲台电脑默认用户目录下没有任何 AI 编程日志，系统启动后也会自动回退展示内置评测综合档案，不会出现白屏或报错；
   - 点击左侧项目栏上方的 **`+ 导入`** 按钮，可现场演示三种真实采集能力：
     - **一键实扫当前源码库**：现场对 `VibeResume` 自身 Python 代码树执行实时 AST 符号与依赖扫描；
     - **一键实时解压二进制日志**：现场调用 `zstd` 引擎实时解压仓库自带的 `Codex (.jsonl.zst)` 与 `DeepSeek Harness (.v4.jsonl.zstd)` 原始二进制会话流；
     - **U 盘文件直传**：直接从浏览器选择 U 盘中携带的任意 `.jsonl` / `.zst` / `.zstd` / `.md` 日志文件上传脱敏解析，或填入讲台电脑上的任意代码目录路径。
3. **`.env` 支持热更新**：启动 `python cli.py serve --port 8010` 后再修改 `.env` 中的 `DEEPSEEK_API_KEY` 或切换模型，无需重启服务，刷新网页或发起下一轮对话即刻生效。

---

## 隐私与安全说明

- **100% 本地只读解析**：日志采集器仅以只读方式解析本机会话记录与源码 AST，**绝不修改或删除**你的任何项目文件与历史记录。
- **敏感密钥自动脱敏**：`src/harvesters.py` 在读取日志与代码片段时内置正则脱敏管道，自动将 `sk-*`、`Bearer *`、`API_KEY=*` 等敏感凭据掩码为 `[REDACTED]`。
- **Git 隐私强隔离**：`.gitignore` 默认忽略 `.env` 以及 `runs/` 下所有本机实时会话与导出简历，防止个人路径或密钥意外提交。

---

## 系统架构与多智能体分工

```mermaid
flowchart TB
    subgraph Local["本地只读取证与确定性工具层"]
        LOGS["跨工具会话日志<br/>Claude / Codex(.zst) / DSH(.zstd) / Antigravity"]
        CODE["本地项目代码库<br/>AST 符号与依赖扫描 + Prompt >320字转贴质疑"]
        JDS["16 岗校招基准库 + 免爬虫外部真实 JD 解析器"]
    end

    subgraph Engine["状态驱动动态编排与控制层"]
        LEDGER["ClaimEvidenceLedger<br/>共享黑板状态 + 反向证据链溯源账本"]
        ROUTER["混合调度器<br/>L1 确定性门禁 + L2 LLM 策略路由"]
        GATES["四重实时控制门禁<br/>相关性偏题隔离 / 6项反注水审计 / 循环熔断 / 收敛判停"]
    end

    subgraph Agents["4 个职责正交的业务智能体"]
        A1["Agent 1 · ForensicsAgent<br/>代码与交互取证官"]
        A2["Agent 2 · JobMatchAgent<br/>岗位匹配与可视化分析师"]
        A3["Agent 3 · CoachAgent<br/>面试质询、微实验排期与 1v1 伴学教练"]
        A4["Agent 4 · ResumeAgent<br/>STAR 简历主编与 HTML/DOCX/PDF 导出官"]
    end

    LOGS & CODE --> A1
    JDS --> A2
    A1 & A2 & A3 & A4 <--> LEDGER
    LEDGER <--> ROUTER
    ROUTER --> GATES --> A1 & A2 & A3 & A4
```

| 智能体 | 核心职责 | 绑定的确定性 Python 工具与校验器 |
| :--- | :--- | :--- |
| **`ForensicsAgent`** | 交叉比对源码 AST 与 Prompt 历史，剥离复制粘贴长文本水分，划分 `VERIFIED_CORE` / `AI_DELEGATED` / `UNSUPPORTED`，证伪夸大自述 | `analyze_user_turn_authenticity`、`validate_forensics_output` |
| **`JobMatchAgent`** | 计算「项目表面技术栈 vs 个人实证能力」双轨岗位适配度，识别硬门槛错位并生成双柱对比图与六维雷达图 | `score_jobs_against_forensics`、`parse_raw_jd_text`、`render_job_match_charts` |
| **`CoachAgent`** | 基于 27 项微实验库生成受准备时长（`prep_days × hours_per_day`）硬约束的补全计划、模拟面试追问与 1v1 苏格拉底伴学 | `build_gap_experiment_candidates`、`run_study_tutor_turn`、`validate_coach_output` |
| **`ResumeAgent`** | 依据证据账本撰写单项目或多项目综合 STAR 简历，接受联合对质打回修订（`v1 → v2`），导出三格式简历文件 | `export_resume_all_formats`（HTML / DOCX / PDF）+ 6 项反注水门禁 `validate_resume_output` |

---

## 命令行（CLI）与离线测试速查

所有命令均在仓库根目录下运行：

```bash
# 1. 离线全链路工程单测（无需联网、无需 API Key，验证日志解压/转贴质疑/门禁/Web API 等 9 大套件）
python -m unittest discover -s tests -v

# 2. 启动可视化 Web 工作台（默认监听 127.0.0.1:8010）
python cli.py serve --port 8010

# 3. 命令行扫描本机 4 大 AI 编程工具历史会话
python cli.py harvest

# 4. 命令行免爬虫解析任意招聘 JD 原文
python cli.py parse-jd --title "AI Agent 研发实习生" --text "熟悉 Python、Pydantic Schema 校验、HTTPX 接口调用与单元测试，了解 SQLite 或 RAG 优先。"

# 5. 单独调用任一智能体执行独立任务（支持 --input 传入自定义 JSON）
python cli.py run-agent forensics
python cli.py run-agent jobmatch
python cli.py run-agent coach
python cli.py run-agent resume

# 6. 命令行运行多智能体群聊场景与反向证据链溯源
python cli.py chat --scenario TC-03 --strategy dynamic
python cli.py trace --run runs/TC-03_dynamic.json --decision D-04

# 7. 运行全部 5 组动态调度 vs 固定轮询量化对照实验
python cli.py benchmark
```

---

## 目录结构

```text
save-VibeCoding/
├── cli.py                      # 命令行入口（harvest / parse-jd / run-agent / chat / trace / benchmark / serve）
├── requirements.txt            # 跨版本 Python (3.10~3.14) 依赖清单
├── .env.example                # 多平台大模型接口配置模板（ECNU AI / DeepSeek / OpenAI 兼容）
├── src/
│   ├── config.py               # 环境配置与跨平台安全文件名工具
│   ├── schemas.py              # Pydantic 2 强类型数据契约与黑板协议模型
│   ├── harvesters.py           # 4 大 AI 工具日志采集器、AST 扫描器与 Prompt 转贴质疑分析器
│   ├── llm_client.py           # OpenAI 兼容 HTTP 客户端（JSON 模式、重试退避与精确 Token 计量）
│   ├── tools.py                # 双轨岗位评分、27 项微实验库、免爬虫 JD 解析与 Matplotlib 图表渲染
│   ├── exporter.py             # HTML / Word (.docx) / 原生中文 (.pdf) 简历导出引擎
│   ├── validators.py           # 4 智能体确定性输出门禁与 6 项反注水合规校验器
│   ├── agents/                 # Forensics / JobMatch / Coach / Resume 四智能体实现
│   ├── engine/                 # 证据账本 Ledger、L1+L2 动态编排器、流式群聊与 1v1 交互伴学引擎
│   └── web/                    # ThreadingHTTPServer 后端与单页 Harness 风格玻璃盒工作台
├── data/                       # 16 岗校招基准库、仿真评测项目集、5 组对照场景与压缩日志样本
├── tests/                      # 离线确定性单元测试套件（Mock LLM 零网络验证全链路）
├── docs/                       # 系统架构设计与量化对照实验报告
└── runs/                       # 官方脱敏基准评测轨迹、图表与三格式简历样例
```
