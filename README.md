# MewHelp 电商智能客服 · 第三章：知识库与向量语义检索

FastAPI + LangChain 的电商售后客服服务。第一章是 SSE 流式聊天，第二章在聊天上叠加 Function Calling 工具链；本章把 `query_faq` 的内部实现从 MySQL `LIKE` 关键词查表升级为 **dense 向量语义检索**：`data/kb/` 下的 Markdown 语料与 `faq` 表经结构感知切分写入 MySQL `knowledge_chunks`，向量写入 Milvus Lite 集合 `knowledge`，双写状态可断点续跑；另提供离线建库/挖掘命令，以及召回、挖掘、工具选择三个打真实上游的评估。会话与消息仍以 MySQL 为唯一事实源。

## 环境

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- MySQL 8.0（异步驱动 `aiomysql`）
- Milvus Lite（`pymilvus==3.0.3` + `milvus-lite==3.2.2`，随依赖装在本地，不需要 Docker）

```bash
uv sync
```

> 国内网络：镜像只作为一次性参数传给命令，例如 `uv sync --default-index https://pypi.tuna.tsinghua.edu.cn/simple`（或设 `UV_DEFAULT_INDEX`）。**不要设 `UV_INDEX_URL`**：`uv run` 会把它写进 `uv.lock` 的 registry URL，让锁文件出现无关 diff；若已发生，`git checkout uv.lock` 复原。

## 配置

```bash
cp .env.example .env
```

编辑 `.env`：

```dotenv
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
LLM_API_KEY=sk-your-key
LLM_TEMPERATURE=0.3
LLM_MAX_OUTPUT_TOKENS=1024
LLM_CONTEXT_TOKENS=4000
BRAND_NAME=MewShop
SERVICE_CHANNEL=在线客服
DATABASE_URL=mysql+aiomysql://root:your-password@127.0.0.1:3306/mewhelp_ch02?charset=utf8mb4
TEST_DATABASE_URL=mysql+aiomysql://root:your-password@127.0.0.1:3306/mewhelp_ch02_test?charset=utf8mb4
TOOL_TIMEOUT_SECONDS=5
TOOL_MAX_ATTEMPTS=2
DEMO_USER_ID=web-demo
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_API_KEY=sk-your-key
EMBEDDING_DIMENSION=1024
KNOWLEDGE_MILVUS_URI=./data/knowledge.db
KB_DOCS_DIR=./data/kb
KB_CHUNK_MAX_CHARS=600
KB_CHUNK_OVERLAP_CHARS=80
KB_TABLE_ROWS_PER_CHUNK=6
KB_TOP_K=3
KB_MIN_SCORE=0.55
```

- `DATABASE_URL` 是开发库，`TEST_DATABASE_URL` 是测试库（仅测试用例会清空测试库）。
- `TOOL_TIMEOUT_SECONDS` / `TOOL_MAX_ATTEMPTS` 控制工具执行超时与重试（`create_ticket` 固定不重试）。
- `DEMO_USER_ID` 是聊天页固定使用的用户标识。
- 所有上游都按 OpenAI 兼容协议接入；切换 GPT/Claude 网关/DeepSeek/Ollama 时只改 LLM 三项。Ollama 无密钥时 `LLM_API_KEY` 填任意占位值（如 `ollama`）。
- `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` / `EMBEDDING_API_KEY` / `EMBEDDING_DIMENSION`：OpenAI 兼容的嵌入接口。本章用硅基流动 `BAAI/bge-m3`，1024 维、L2 归一化；维度必须与 Milvus 集合一致，换模型/维度后要用 `--recreate-collection` 重建集合并全量重嵌。
- `KNOWLEDGE_MILVUS_URI`：Milvus Lite 的**数据目录**，不是单个文件。Milvus Lite 3.x 会在该路径建目录（内含 `LOCK`、collection 数据等），同一数据目录同时只允许一个进程持有。
- **键名不能叫 `MILVUS_URI`**：`pymilvus` 在 import 阶段自己调 `load_dotenv()` 并把 `MILVUS_URI` 当服务端 URI 解析；`.env` 里出现 `MILVUS_URI=./data/knowledge.db` 会让 import 直接抛 `ConnectionConfigException: Illegal uri`。因此键名加 `KNOWLEDGE_` 前缀，`.env` 与 `.env.example` 里都不保留 `MILVUS_URI`。
- `KB_DOCS_DIR`：Markdown 语料目录；`KB_CHUNK_MAX_CHARS` / `KB_CHUNK_OVERLAP_CHARS` / `KB_TABLE_ROWS_PER_CHUNK`：结构感知切分参数（表格按行分组且每块复刻表头，代码块整块保留）。
- `KB_TOP_K`：检索器（`KnowledgeRetriever`）在调用方不传 `limit` 时的**默认**返回条数，不是工具侧的在线上限。`query_faq` 的返回条数由第二章冻结的 `QueryFAQInput.limit` 约束（1–5，默认 3），本章不改该契约。
- `KB_MIN_SCORE=0.55`：余弦相似度阈值，按召回评估实测校准：最差负例 0.4487、最弱正例 0.6453，0.55 让两侧余量都大于 0.09。低于阈值的候选直接丢弃，负例不会进入 MySQL 回取。（重建后重新嵌入会有 ±0.001 级浮动，取舍不变。）

`.env` 已被 `.gitignore` 忽略，禁止提交真实密钥。

## 建表与种子

表结构分两份 DDL：`sql/init.sql` 提供第二章的四张表（`conversations` / `messages` / `faq` / `tickets`），`sql/ch03ddl.sql` 追加本章两张表（`knowledge_chunks` 原文权威源 + `qa_extraction_staging` 挖掘暂存）。应用不会自动建表，两个库都要应用两份 DDL。种子数据见 `sql/seed_ch02.sql`。

```bash
mysql -uroot --default-character-set=utf8mb4 -e "CREATE DATABASE IF NOT EXISTS mewhelp_ch02 CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;"
mysql -uroot --default-character-set=utf8mb4 -e "CREATE DATABASE IF NOT EXISTS mewhelp_ch02_test CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;"
mysql -uroot --default-character-set=utf8mb4 mewhelp_ch02 < sql/init.sql
mysql -uroot --default-character-set=utf8mb4 mewhelp_ch02_test < sql/init.sql
mysql -uroot --default-character-set=utf8mb4 mewhelp_ch02 < sql/ch03ddl.sql
mysql -uroot --default-character-set=utf8mb4 mewhelp_ch02_test < sql/ch03ddl.sql
mysql -uroot --default-character-set=utf8mb4 mewhelp_ch02 < sql/seed_ch02.sql
```

种子 FAQ 里有 4 条与 `data/kb` 文档直接矛盾（运费怎么算、商品保修多久、发票怎么开、客服服务时间），建库时按 `FAQ_SKIP_RULES` 跳过，只迁 3 条不冲突的。`data/kb` 内部「运费 10 元 vs 6 元」的文档矛盾则**有意保留**（见「已知限制」）。

## 启动

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

启动后浏览器打开：

```text
http://127.0.0.1:8000/
```

聊天页提供客服对话界面：消息气泡、SSE 逐字渲染、工具执行徽标（badge）、`Enter` 发送、`Shift + Enter` 换行、回复中可点停止、新对话重置。无需额外前端构建步骤。

- 请在仓库根目录运行上述命令。
- 缺少必要的 `.env` 键或数据库不可用时，服务启动会报错；生成式 API 文档见 `/docs`。
- 首轮 `conversation_id` 为 `null`，`meta` 事件会返回数字会话 id；继续第二轮时把该数字填入请求的 `conversation_id`。聊天页会自动完成这一步。
- Milvus Lite 是单进程独占数据目录：Web 服务运行时不要同时跑建库/挖掘命令，否则后启动的一方会报「另一个进程正在使用同一个 Milvus Lite 库」。

## 工具

模型每轮最多决策调用一个工具（只执行第一个 tool call），工具结果作为事实依据回填给最终回答。

| 工具名 | 标签 | 参数 | 数据来源 |
| --- | --- | --- | --- |
| `query_order` | 订单查询 | `order_id` | mock（确定性） |
| `query_product` | 商品查询 | `product_id` | mock（确定性） |
| `query_logistics` | 物流查询 | `order_id` | mock（确定性） |
| `query_faq` | FAQ 查询 | `query`、`limit` | Milvus 集合 `knowledge` 向量检索 + MySQL `knowledge_chunks` 回取 |
| `create_ticket` | 创建工单 | `description`、`ticket_type` | MySQL `tickets` 表 |

工具执行由 `app/tools/registry.py` 统一走“参数校验 → `asyncio.wait_for` 超时 → 重试（`create_ticket` 除外）”，失败返回结构化 `ok=false` + `error`。商品/订单/物流为确定性 mock 数据（`app/tools/mock_data.py`）。

`query_faq` 的入参/出参契约与第二章完全一致，本章只替换内部实现：用户原话 → BGE-M3 嵌入 → Milvus 余弦 Top-K → `KB_MIN_SCORE` 过滤 → MySQL 回取原文。检索是 **dense 单路**（无关键词/BM25、无混合、无重排）。

## 接口

### 流式对话（工具链）

`POST /api/chat/stream`

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  --data-binary @demo/chat-round1.json
```

SSE 事件：`meta` →（可能 `tool`*）→ `token`* → `done`；失败时 `meta` → `error`。

| 事件 | 含义 |
| --- | --- |
| `meta` | 会话元信息（`conversation_id`、`user_id`） |
| `tool` | 工具执行状态：`status=running`（`name`/`label`/`args`）或 `status=done`（`name`/`label`/`ok`/`duration_ms`） |
| `token` | 最终回答逐字增量（`delta`） |
| `done` | 完成（`conversation_id`、`finish_reason=stop`） |
| `error` | 失败（`code`：`context_budget` / `upstream_error` / `empty_response` / `database_error`） |

- 流开始前的校验失败返回普通 HTTP JSON（不建立 SSE 流）：请求字段非法 → `422`；会话不存在 → `404`；数据库/服务不可用 → `503`；系统提示 + 当前消息超出 token 预算 → `413`。
- 流开始后的失败走 `meta` → `error`。
- 知识库检索用例：`demo/kb-queries.json` 是「邮费是多少」的请求体（工具徽标为 `FAQ 查询`）。实测回答（验收口径：满 99 包邮 / 未满 10 元）：「单笔订单满 99 元包邮，未满 99 元收取 10 元运费；偏远地区运费另计。请问您要下单的收货地址在哪个地区？我可以帮您进一步确认。」——检索命中 FAQ「运费怎么算」，回答只按该 FAQ 条目给 10 元，不罗列另一份文档的 6 元。

同一 `conversation_id` 的后续轮次只回放“完整轮次的 user + final assistant”，工具调用/工具结果只落库、不回放；会话与消息存 MySQL，重启不丢（锁为单进程内的每会话 `asyncio.Lock`）。

### 售后信息提取

`POST /api/after-sales/extract`（沿用第一章的结构化提取）

```bash
curl -X POST http://127.0.0.1:8000/api/after-sales/extract \
  -H "Content-Type: application/json" \
  --data-binary @demo/after-sales.json
```

返回：

```json
{"order_id":"A12345","issue_type":"exchange","expected_resolution":"换一个新的耳机"}
```

`issue_type` 枚举：`refund`、`return_refund`、`exchange`、`reshipment`、`repair`、`logistics_issue`、`other`。

> 说明：以上命令使用 `--data-binary @file` 读取 `demo/` 下的 UTF-8 payload 文件。Windows Git Bash 下内联中文 `curl -d` 可能被终端转码导致 body 解析失败；文件方式能保证 UTF-8 原样发送。

## 知识库命令

### 建库

```bash
uv run python scripts/build_knowledge.py --docs data/kb --recreate-collection
```

| 开关 | 作用 |
| --- | --- |
| `--docs DIR` | Markdown 目录，缺省取 `KB_DOCS_DIR` |
| `--recreate-collection` | 先删除并重建 Milvus 集合，再把所有行重置为 `pending`（换嵌入模型/维度、或向量库损坏后必须用） |
| `--only-pending` | 只补未向量化的 `pending` 行；不重新解析文档、不写行、不清理（中断后的恢复路径） |
| `--no-prune` | 不删除本次未产出的旧块（增量写入；挖掘命令内部固定使用该语义） |
| `--simulate-crash-after N` | 演示断点续跑：嵌入 N 批后故意抛 `InjectedCrash` 退出（exit 1，未完成的行留在 `pending`） |

流程：解析 `*.md` + `faq` 表 → 自然键 upsert 进 `knowledge_chunks` → 分批嵌入 → upsert 进 Milvus 集合 `knowledge` → 回填 `vector_id` 并标 `done`。任一步失败/中断的行保持 `pending`，重跑同一条命令（或 `--only-pending`）补齐。中断后恢复的实测：中断后 `pending=23`，`--only-pending` 补 23 行后 `pending=0`、`vector_id IS NULL` 为 0、Milvus 行数 55 == `done` 55。

当前语料：`data/kb` 六篇 Markdown 切 52 块 + 3 条不冲突 seed FAQ = 55 块全量向量化。

### 挖掘历史对话

```bash
uv run python scripts/mine_chat_knowledge.py --max-conversations 20
```

| 开关 | 作用 |
| --- | --- |
| `--batch-size N` | 每次 LLM 调用合并的会话数，默认 5 |
| `--max-conversations N` | 只处理最早的前 N 个会话，缺省全部 |
| `--dedupe-threshold F` | 语义去重的余弦阈值，默认 0.92 |

读 `conversations` / `messages` 的完整轮次 → 分批让 LLM 抽 Q&A（`temperature=0`，保证可复跑）→ 写 `qa_extraction_staging` → 精确去重 + 余弦语义去重 → 保留项入 `knowledge_chunks` 并向量化。固定 `prune=False`：挖掘是增量生产者，不会自动删除上次挖到的数据（陈旧挖掘行由去重逻辑与 `--recreate-collection` 处理）。入库时与其他来源一致，`is_key_clause` 由答案文本跑关键条款关键词规则得出（答案含「运费/退货/退款/保修…」即为 1），不再固定为 0。

### 定时任务示例

Windows `schtasks`（每日 03:00 挖掘历史对话）：

```powershell
schtasks /Create /TN "MewHelpMineKnowledge" /SC DAILY /ST 03:00 /TR "cmd /c cd /d D:\code\MewHelp && uv run python scripts/mine_chat_knowledge.py >> data\mine.log 2>&1" /F
schtasks /Query /TN "MewHelpMineKnowledge"
schtasks /Run /TN "MewHelpMineKnowledge"
schtasks /Delete /TN "MewHelpMineKnowledge" /F
```

Linux cron（同一作业）：

```cron
0 3 * * * cd /path/to/MewHelp && uv run python scripts/mine_chat_knowledge.py >> data/mine.log 2>&1
```

> 注意：挖掘会打开 `KNOWLEDGE_MILVUS_URI` 指向的数据目录，Milvus Lite 同一目录只允许一个进程；与正在运行的 Web 服务并发会因数据目录锁失败，需要错峰/停服务，或把向量库换成 Milvus Standalone（本期未提供）。

## 测试

```bash
uv run pytest -q
```

测试库为 `TEST_DATABASE_URL` 指定的 `mewhelp_ch02_test`，用例前后自动清理；测试拒绝清理不含 `test` 的库名。

## 评估

三个评估都打真实上游（LLM / 嵌入接口 / 真实 Milvus），修改工具/检索/挖掘 Prompt 或阈值后必须重跑：

```bash
uv run python -m evals.run_tool_eval
uv run python -m evals.run_kb_eval
uv run python -m evals.run_mining_eval
```

- `run_tool_eval`：8 条样例的工具选择准确率 ≥90%；FAQ 用例 `faq_shipping_fee_hit` 必须选中 `query_faq` 且真实命中（`found=true`、答案含「运费」）。
- `run_kb_eval`：8 条换说法正例 + 3 条负例，门禁为 Top-1 ≥0.75、Top-3 ≥0.90、负例全部拒绝；用同一份 embedding 扫 `KB_MIN_SCORE` 0.20–0.60，打印最弱正例/最差负例余量。当前 0.55 的实测：Top-1 6/8、Top-3 8/8、负例拒绝 3/3，校准值最差负例 Top-1 = 0.4487、最弱正例 Top-1 = 0.6453（重建后复测 0.4480 / 0.6460，中点仍 0.5470）。
  > 口径提醒：以上数字是在 **55 块文档语料**（`data/kb` 六篇 + `faq` 表 3 条）上测的。跑过挖掘后，新增的 `mined` 块会参与排序——实测加 3 条 mined 行就有 mined「邮费是多少」块把 `退换货运费承担` 挤出 Top-3，Top-3 掉到 7/8、门禁 FAIL。**挖掘入库后必须重跑召回评估**，必要时重新校准阈值。
- `run_mining_eval`：4 条标注会话，三条门禁——必抽问法出现、禁止问法不出现、每条抽出的答案都要能在对话里找到 ≥6 字连续片段（防编造）。

## 章节分支与发布

`main` 是累积主干，永远等于「最新完成的那一章」。每章开一条短分支开发，完成后 fast-forward 合回 `main`，并在合完的位置打 tag，用 tag 固化章节快照：

| tag | 内容 |
| --- | --- |
| `ch01-final` | 第一章：纯聊天 + SSE |
| `ch02-final` | 第二章：Function Calling 工具链 |
| `ch03-final` | 第三章：知识库与向量语义检索 |

日常流程（以第四章为例）：

```bash
git checkout main && git pull
git checkout -b ch04-<topic>
# ... 实现、评审、测试 ...
git checkout main && git merge --ff-only ch04-<topic>
git tag ch04-final
git push origin main --tags
```

- 想复现某一章的状态：`git checkout ch02-final`（tag 指向的提交始终可检出，不依赖分支是否还在）。
- `ch01-pure-chat` / `ch02-function-calling` / `ch03-vector-retrieval` 三条旧分支保留为只读快照，方便按章对照；新章节不再新增长期分支。
- 远端 `origin` 在 GitHub，默认分支是 `main`。

## 已知限制

- 在线检索是 dense 单路：只用 BGE-M3 稠密向量做余弦检索，没有关键词/BM25、没有稀疏向量、没有混合检索、没有 rerank 重排。
- Milvus Lite 单进程独占数据目录：数据目录锁由打开它的进程持有到进程退出，所以在线服务、建库、挖掘不能同时使用同一个 `KNOWLEDGE_MILVUS_URI`；`MilvusClient.close()` 只关闭 client，不释放该锁。
- 知识库单例（`app/knowledge/service.py`）不在应用 shutdown 时关闭：`app/main.py` 的 lifespan 没接 `reset_knowledge_service`，Web 进程退出时由操作系统回收客户端；数据目录锁也因此跟进程退出释放。需要优雅关闭时由调用方（测试/CLI）显式 `aclose`。
- 代码块可能超过 `KB_CHUNK_MAX_CHARS`：按设计切分时把围栏代码块当作不可切分整块，长度上限对代码块不生效（普通段落/列表仍按上限切）。
- 运费 10 元 / 6 元的文档冲突是**有意保留**的文档矛盾：`data/kb/product-faq.md` 的「运费怎么算」写 10 元，`data/kb/billing-shipping.md` 的「运费与包邮」写 6 元。检索层以 FAQ 条目为 Top-1；回答层由 agent system prompt 明确「多条知识矛盾时以 `category` 含 FAQ 的条目为准，只按该条目作答」，所以验收回答只给「满 99 元包邮 / 未满 10 元」，不罗列 6 元。seed FAQ 里同题的旧条目因与文档冲突在建库时被跳过。
- 挖掘质量取决于 LLM：prompt 会拒绝「暂时无法确认/转接人工」这类兜底话术，但抽取仍可能漏问答或抽错；改 prompt 后用 `run_mining_eval` 的标注样例验收。
- 每轮只执行第一个工具调用，不做多工具并行，也没有 Agent 循环。
- 订单、商品、物流为确定性 mock 数据，不接真实业务系统。
- 每会话锁是单进程内存 `asyncio.Lock`，仅单 worker 有效；多进程部署需换分布式锁。
- `create_ticket` 工单号碰撞重试有界、工具层不重试，没有跨请求幂等去重。
- token 预算使用 LangChain 近似计数，对中文会低估；本轮工具调用/工具结果 JSON 未计入 `build_agent_messages` 的预留（4000 token 演示预算下可接受，抬近上限前需重估）。
- 评估是关键词 / 工具选择 / 召回 / 挖掘标注的 smoke check，不是语义等价或安全性的形式化证明。
