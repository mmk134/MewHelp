# MewHelp 电商智能客服 · 第二章：Function Calling 工具链

FastAPI + LangChain 的电商售后客服服务。本章在 SSE 流式聊天上叠加 Function Calling 工具链：模型决策调用一个工具（订单/商品/物流/FAQ/工单），工具结果落库后，最终回答逐字流式返回。会话与消息以 MySQL 为唯一事实源。

## 环境

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- MySQL 8.0（异步驱动 `aiomysql`）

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
```

- `DATABASE_URL` 是开发库，`TEST_DATABASE_URL` 是测试库（仅测试用例会清空测试库）。
- `TOOL_TIMEOUT_SECONDS` / `TOOL_MAX_ATTEMPTS` 控制工具执行超时与重试（`create_ticket` 固定不重试）。
- `DEMO_USER_ID` 是聊天页固定使用的用户标识。
- 所有上游都按 OpenAI 兼容协议接入；切换 GPT/Claude 网关/DeepSeek/Ollama 时只改 LLM 三项。Ollama 无密钥时 `LLM_API_KEY` 填任意占位值（如 `ollama`）。

`.env` 已被 `.gitignore` 忽略，禁止提交真实密钥。

## 建库与种子

表结构由 `sql/init.sql` 提供（`conversations` / `messages` / `faq` / `tickets` 四张表），应用不会自动建表。种子数据见 `sql/seed_ch02.sql`。

```bash
mysql -uroot --default-character-set=utf8mb4 -e "CREATE DATABASE IF NOT EXISTS mewhelp_ch02 CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;"
mysql -uroot --default-character-set=utf8mb4 -e "CREATE DATABASE IF NOT EXISTS mewhelp_ch02_test CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;"
mysql -uroot --default-character-set=utf8mb4 mewhelp_ch02 < sql/init.sql
mysql -uroot --default-character-set=utf8mb4 mewhelp_ch02_test < sql/init.sql
mysql -uroot --default-character-set=utf8mb4 mewhelp_ch02 < sql/seed_ch02.sql
```

种子 FAQ 故意把“运费怎么算”写进 `question`/`answer`/`category` 而不出现“邮费”字面，用于制造“邮费”字面漏召回（评估会校验 `query_faq` 用用户原话关键词、不自行改写）。

## 启动

```bash
uv sync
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

## 工具

模型每轮最多决策调用一个工具（只执行第一个 tool call），工具结果作为事实依据回填给最终回答。

| 工具名 | 标签 | 参数 | 数据来源 |
| --- | --- | --- | --- |
| `query_order` | 订单查询 | `order_id` | mock（确定性） |
| `query_product` | 商品查询 | `product_id` | mock（确定性） |
| `query_logistics` | 物流查询 | `order_id` | mock（确定性） |
| `query_faq` | FAQ 查询 | `query`、`limit` | MySQL `faq` 表 |
| `create_ticket` | 创建工单 | `description`、`ticket_type` | MySQL `tickets` 表 |

工具执行由 `app/tools/registry.py` 统一走“参数校验 → `asyncio.wait_for` 超时 → 重试（`create_ticket` 除外）”，失败返回结构化 `ok=false` + `error`。商品/订单/物流为确定性 mock 数据（`app/tools/mock_data.py`）。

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

## 测试

```bash
uv run pytest -q
```

测试库为 `TEST_DATABASE_URL` 指定的 `mewhelp_ch02_test`，用例前后自动清理；测试拒绝清理不含 `test` 的库名。

## 工具选择评估

```bash
uv run python -m evals.run_tool_eval
```

评估会真实调用 `.env` 配置的上游，检查模型在 8 条样例上是否选对工具（目标准确率 ≥90%，并校验“邮费”字面漏召回成立）。修改工具 Prompt 后必须重跑。

## 已知限制

- 每轮只执行第一个工具调用，不做多工具并行，也没有 Agent 循环。
- FAQ 检索走 MySQL `LIKE` 字面匹配，未接入向量检索 / RAG。
- 订单、商品、物流为确定性 mock 数据，不接真实业务系统。
- 每会话锁是单进程内存 `asyncio.Lock`，仅单 worker 有效；多进程部署需换分布式锁。
- `create_ticket` 工单号碰撞重试有界、工具层不重试，没有跨请求幂等去重。
- token 预算使用 LangChain 近似计数，对中文会低估；本轮工具调用/工具结果 JSON 未计入 `build_agent_messages` 的预留（4000 token 演示预算下可接受，抬近上限前需重估）。
- 评估是关键词 / 工具选择 smoke check，不是语义等价或安全性的形式化证明。
