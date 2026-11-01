# 电商智能客服系统 · 第二章：Function Calling 工具链设计

- 日期：2026-11-01
- 状态：brainstorm 定稿，待用户书面 spec 评审
- 分支：`ch02-function-calling`
- 验收上游：DeepSeek（OpenAI 兼容协议）

## 1. 背景与目标

在第一章纯对话客服之上，接入真正的业务工具：模型通过 LangChain `@tool` / Function Calling 自主选择工具，单次调用后收敛，把工具结果回灌给模型组织最终回答。聊天仍走现有 SSE 页面，最终回答逐 token 输出；聊天记录（含工具调用与结果）落到 MySQL。

本章完成后应能：

1. 浏览器问“订单 1001 的物流到哪了”，看到模型选择物流工具、气泡显示工具徽章，并按 mock 物流结果作答。
2. 问“退货政策是什么”，`query_faq` 从 MySQL FAQ 表查到并作答。
3. 问“邮费是多少”，`query_faq` 查不到（预期漏召回），如实说明没有找到，并记录该缺口。

## 2. 范围

### 本章做

- FastAPI + SQLAlchemy 2.x async + MySQL 的正式分层骨架。
- 四张表的 ORM 模型、异步仓储、会话/消息持久化。
- `query_order`、`query_product`、`query_logistics`、`query_faq`、`create_ticket` 五个 `@tool`。
- 工具注册、参数 Schema 校验、超时重试、结构化错误、结果回灌。
- 单次工具调用的聊天流水线：决策调用 → 工具执行 → 回灌 → 最终流式回答。
- SSE `tool` 状态帧、页面工具轨迹徽章、数字会话 id。
- MySQL 种子数据与工具选择评估集。
- ch01 售后提取接口保留。

### 本章不做

- 多轮自动循环的 Agent Loop。
- 多工具并行或多工具连续调用。
- 向量检索、RAG。
- 真实电商/物流 API；订单、商品、物流数据只在工具内部 mock。
- 用户登录体系；固定演示用户。
- 多 worker 共享会话锁（本章仍假设单 worker）。

## 3. 已确认的关键决策

| 决策点 | 结论 |
|---|---|
| 历史事实源 | MySQL `conversations` / `messages` 唯一事实源，移除进程内 SessionStore |
| SQLAlchemy | 2.1 async engine + `async_sessionmaker` + `aiomysql` |
| 会话标识 | `conversations.id` 数字主键；首轮创建并在 `meta` 返回 |
| 用户标识 | 固定 `web-demo` |
| 工具调用形态 | 第一次 `bind_tools` 非流式决策；最终回答不带工具、流式输出 |
| 工具数量 | 每轮最多执行一个 `tool_call`；取第一个，记录额外调用告警 |
| 工具失败 | 结构化错误结果回灌模型，不直接中断 SSE |
| 工单 | `create_ticket` 成功后把会话状态置为“已转人工” |
| 事务 | 工具副作用与本轮消息同一 DB session，最终成功才提交 |
| 测试库 | 独立 `mewhelp_ch02_test`，不污染 `mewhelp_ch02` |
| 页面 | 聊天页改造走 Vibe Coding 例外，不套 TDD/code review |

## 4. 版本与文档事实

2026-11-01 通过 Context7 MCP 与 PyPI 版本查询确认：

- SQLAlchemy 最新 2.1.3；异步 MySQL 使用 `create_async_engine("mysql+aiomysql://...?charset=utf8mb4")`、`async_sessionmaker`。
- `aiomysql` 最新 0.3.2；MySQL 8 `caching_sha2_password` 认证需要 `cryptography`，最新 50.0.2。
- LangChain 1.4.7 已安装；`@tool(args_schema=PydanticModel)` 支持参数 Schema；`bind_tools` 后的 `AIMessage.tool_calls` 包含 `name` / `args` / `id`；`ToolMessage(content=..., tool_call_id=...)` 用于回灌。
- FastAPI 0.141.1 原生 SSE 已在第一章验证。
- 若实测依赖或 DeepSeek tool-calling 与预期冲突，停下报告，不更换技术栈或静默降级。

## 5. 架构

```
app/
  db/
    base.py                  DeclarativeBase
    engine.py                async engine / async_sessionmaker
    models.py                Conversation / Message / FAQ / Ticket
    repositories/
      conversations.py       会话、消息、会话状态
      faq.py                 FAQ LIKE 查询
      tickets.py             工单创建
  tools/
    schemas.py               五个工具的 Pydantic 参数模型
    mock_data.py             order/product/logistics 确定性 mock
    business.py              query_faq / create_ticket
    registry.py              注册、校验、超时重试、结果封装
    labels.py                工具展示名映射
  services/
    chat.py                  单轮工具链编排、流式输出、落库
  routers/
    chat.py                  薄 HTTP/SSE 层
```

职责边界：

- `db/` 只做模型、连接、查询与写入，不调用模型、不发 SSE。
- `tools/` 只做工具函数、参数 Schema、执行封装；不负责 HTTP 或最终回答。
- `services/chat.py` 负责会话解析、历史重建、决策/执行/回灌/流式/事务提交；不直接编码 SSE 字符串。
- `routers/chat.py` 负责请求校验、SSE 事件编码、错误状态映射。
- 工具按请求构建，闭包注入当前 `AsyncSession` 与 `conversation_id`；不允许全局可变 DB 上下文。

## 6. 数据库与配置

### 6.1 配置

新增 `.env` 键，`.env.example` 只放占位值：

```dotenv
DATABASE_URL=mysql+aiomysql://root:your-password@127.0.0.1:3306/mewhelp_ch02?charset=utf8mb4
TEST_DATABASE_URL=mysql+aiomysql://root:your-password@127.0.0.1:3306/mewhelp_ch02_test?charset=utf8mb4
TOOL_TIMEOUT_SECONDS=5
TOOL_MAX_ATTEMPTS=2
DEMO_USER_ID=web-demo
```

- `DATABASE_URL` 必填；真实 `.env` 不提交。
- 启动时做一次 `SELECT 1` 连通性检查；数据库不可用时启动失败并指明配置键。
- 测试库由测试准备步骤执行 `sql/init.sql` 建表；测试 fixture 负责清空数据，不自动建生产库。

### 6.2 ORM 模型

- `Conversation`：`id`、`user_id`、`status`、`created_at`、`updated_at`。
- `Message`：`id`、`conversation_id`、`role`、`content`、`tool_calls`(JSON)、`tool_call_id`、`created_at`。
- `FAQ`：`id`、`question`、`answer`、`category`、`created_at`、`updated_at`。
- `Ticket`：`ticket_no`、`conversation_id`、`description`、`ticket_type`、`status`、`created_at`。
- 枚举使用 SQLAlchemy `Enum` 映射 MySQL ENUM；JSON 字段使用 `JSON`。
- 表中已有外键与索引，ORM 不重复建表；README 明确 `sql/init.sql` 是 schema 来源。

### 6.3 会话与锁

- 首轮无 `conversation_id`：插入 `conversations`，先提交，拿到数字 id。
- 后续传入数字 id：查询会话；不存在则在流开始前返回 404。
- 每会话一把进程内 `asyncio.Lock` 做并发串行化；锁不承载历史，单 worker 有效。
- 历史读取、模型调用、工具执行、最终提交都在锁内完成。

### 6.4 事务

- 每轮使用一个 `AsyncSession`。
- 工具查询/写入与消息写入共享该 session。
- 完整成功后一次性提交 user / assistant(tool_calls) / tool / assistant(final)。
- 取消、上游失败、空回答、提交失败：回滚，不留下半轮消息；`create_ticket` 的工单和会话状态一并回滚。
- `done` 只在提交成功后发送。

## 7. 种子数据

`sql/seed_ch02.sql`，固定主键 + `ON DUPLICATE KEY UPDATE`，可重复执行。

- FAQ 6 条：
  1. 退货政策是什么？— 售后
  2. 怎么申请换货？— 售后
  3. 商品保修多久？— 售后
  4. 发票怎么开？— 发票
  5. 一般多久发货？— 物流
  6. 客服服务时间是什么？— 服务
- FAQ 中故意不出现“邮费 / 运费 / 包邮”等词，保证“邮费是多少”是预期漏召回。
- `conversations` 1 条：`id=1`、`user_id=seed-user`、`status=已结束`。
- `messages` 2 条：该会话的 user / assistant 示例。
- `tickets` 1 条：`T20260701001`，关联会话 1，类型咨询，状态已处理。

种子数据用于演示与开发库检查；测试用例自行插入最小数据，不依赖种子。

## 8. 五个工具

所有工具使用 LangChain `@tool` + Pydantic `args_schema`，描述面向模型，参数面向业务。

| 工具 | 参数 | 返回 |
|---|---|---|
| `query_order` | `order_id: str` | `order_id/status/items/total/created_at` |
| `query_product` | `product_id: str` | `product_id/name/price/stock/specs` |
| `query_logistics` | `order_id: str` | `order_id/carrier/tracking_no/status/latest_event/events` |
| `query_faq` | `query: str, limit: int=3` | `found: bool, matches: [{question,answer,category}]` |
| `create_ticket` | `description: str, ticket_type: 售后/投诉/咨询` | `ticket_no/ticket_type/status` |

### 8.1 mock 数据

- order/product/logistics 不查表、不接真实 API。
- 以输入 id 的 SHA-256 派生确定性随机种子；同一 id 每次结果一致。
- 返回内容符合真实业务字段形态，不暴露“mock”实现细节。
- 订单 id `1001` 的物流轨迹应稳定可复现，供浏览器验收。

### 8.2 query_faq

- SQLAlchemy `select(FAQ)`，对 question / answer / category 做 `contains(query, autoescape=True)`。
- 空查询或纯空白返回 `found=false`。
- 结果最多 `limit` 条，默认 3，范围 1–5。
- 找不到时返回空列表，不抛异常。

### 8.3 create_ticket

- 参数 Schema 只暴露 `description`、`ticket_type`；`conversation_id` 由请求闭包注入，模型不可伪造。
- 工单号 `T` + 日期时间 + 随机后缀，冲突有限次重试。
- 插入 `tickets`，同时把 `conversations.status` 更新为“已转人工”。
- 事务提交由聊天 service 统一完成，工具内只 flush。

## 9. 工具注册与执行

`ToolRegistry` 按请求构建，持有 5 个工具及每个工具的超时/重试配置。

执行过程：

1. 按名称查找工具；未知工具返回结构化错误。
2. 用 `args_schema` 显式校验参数；校验失败不重试。
3. `asyncio.wait_for(tool.ainvoke(args), timeout)`；默认 5 秒。
4. 超时或瞬时异常最多尝试 2 次；最终失败返回结构化错误。
5. 结果统一序列化为：

```json
{"ok": true, "tool": "query_logistics", "data": {}}
```

```json
{"ok": false, "tool": "query_logistics", "error": {"type": "timeout", "message": "工具执行超时"}}
```

- 工具函数返回 dict/list；registry 负责 `json.dumps(ensure_ascii=False)`。
- 不把堆栈、SQL、数据库连接信息返回给模型或浏览器。
- 工具展示名：订单查询 / 商品查询 / 物流查询 / FAQ 查询 / 创建工单。

## 10. 聊天流水线

### 10.1 请求

`ChatRequest` 调整：

- `message: str`，1–8000 字符。
- `conversation_id: int | None`，必须 ≥1。
- 固定 `user_id = settings.demo_user_id`。

### 10.2 步骤

1. 解析/创建会话；会话不存在时返回 404。
2. 获取会话锁，读取 `messages`，转换为 LangChain 消息。
3. 用 turn-aware 裁剪保留历史；system + 当前用户消息必留。
4. `decision_model = build_chat_model(temperature=0).bind_tools(tools)`。
5. `decision = await decision_model.ainvoke(messages)`。
6. 若无 `tool_calls`：用不绑定工具的模型 `astream(messages)` 生成最终回答。
7. 若有 `tool_calls`：取第一个；发 `tool running`；执行 registry；发 `tool done`；构造 `AIMessage(tool_calls)` 与 `ToolMessage`；用不绑定工具的模型 `astream` 生成最终回答。
8. 收集 token；提交本轮消息；提交成功后发 `done`；失败发 `error`。

- 决策调用不流式，避免工具调用前的文本污染；最终回答必须流式。
- 最终回答模型不绑定工具，确保本章单次工具调用收敛。
- 模型返回多个 tool calls 时只执行第一个并记录告警，不发起第二轮。

## 11. SSE 契约

正常无工具：

```text
event: meta
data: {"conversation_id":2,"user_id":"web-demo"}

event: token
data: {"delta":"..."}

event: done
data: {"conversation_id":2,"finish_reason":"stop"}
```

有工具：

```text
event: meta
data: {"conversation_id":2,"user_id":"web-demo"}

event: tool
data: {"name":"query_logistics","label":"物流查询","status":"running","args":{"order_id":"1001"}}

event: tool
data: {"name":"query_logistics","label":"物流查询","status":"done","ok":true,"duration_ms":18}

event: token
data: {"delta":"您的订单..."}

event: done
data: {"conversation_id":2,"finish_reason":"stop"}
```

- `meta` 一定是第一个事件。
- 工具执行失败仍发 `tool done {ok:false}`，随后继续最终回答；不因工具失败直接发 `error`。
- 决策/最终模型失败才发 `error`。
- 流开始前：422 参数错误、404 会话不存在、413 超预算、5xx 数据库错误，均为普通 JSON。
- 响应头保持 `text/event-stream`、`Cache-Control: no-cache`、`X-Accel-Buffering: no`。

## 12. 持久化与上下文

### 12.1 消息落库

有工具的一轮写 4 条：

1. user：当前用户消息。
2. assistant：content 为空/None，`tool_calls` 为 JSON。
3. tool：工具结果 JSON，`tool_call_id` 对应模型调用 id。
4. assistant：最终回答。

无工具的一轮写 2 条：user、最终 assistant。

- 只持久化一次成功的完整轮次；流内部分内容不落库。
- 历史重建：user → HumanMessage；assistant → AIMessage(content, tool_calls)；tool → ToolMessage(content, tool_call_id)。
- 旧工具调用/结果参与后续上下文。

### 12.2 turn-aware 裁剪

- 以 HumanMessage 为轮次边界分组；一个轮次包含其后的 assistant/tool/assistant。
- 从最近轮次向前保留，直到近似 token 预算用尽；整轮丢弃，绝不拆散 tool call / tool result。
- system + 当前 HumanMessage 固定保留；当前输入超预算返回 413。
- 仍使用 `count_tokens_approximately`，中文低估风险在 README 中说明。

## 13. Prompt 设计

在 ch01 System Prompt 基础上增加工具行为约束：

```text
你可以调用以下工具获取事实：查询订单、查询商品、查询物流、查询 FAQ、创建人工工单。
- 每轮最多调用一个工具。
- 订单/物流类问题先确认订单号；缺失时询问用户，不要猜。
- 政策/流程类问题优先查询 FAQ；FAQ 没有命中时如实说明没有查到。
- 只有用户明确要求人工、投诉升级或强烈要求转人工时，才创建工单。
- 工具结果是事实依据，禁止编造未返回的订单、物流、库存或政策信息。
- 拿到工具结果后，用简洁中文直接回答用户，不要把 JSON 原样倒出。
```

工具描述要明确区分：

- `query_order`：订单状态、金额、商品。
- `query_product`：商品价格、库存、规格。
- `query_logistics`：物流轨迹与最新状态。
- `query_faq`：政策、流程、常见问题。
- `create_ticket`：创建人工工单。

## 14. 错误处理

| 场景 | 行为 |
|---|---|
| 会话不存在 | 流前 404 JSON |
| 参数非法 | 422 JSON |
| 当前输入超预算 | 413 JSON |
| 数据库不可用/建会话失败 | 流前 5xx JSON；启动时连通性检查失败则启动失败 |
| 决策模型失败 | `meta` 后 `error`，不写消息 |
| 工具参数错误/未知工具 | `tool done ok=false`，错误 JSON 回灌，最终回答继续 |
| 工具超时/异常 | 最多 2 次尝试，`tool done ok=false`，回灌错误 |
| 最终模型失败 | `error`，回滚本轮 |
| 客户端断开/取消 | 回滚，不写半轮，不提交工单 |
| DB 提交失败 | `error`，不声称成功 |
| 日志 | 不打印 API key、密码、完整 prompt 或完整用户消息 |

## 15. 测试与评估

### 15.1 测试库

- `mewhelp_ch02_test`，由测试准备步骤执行 `sql/init.sql` 建表。
- 测试 fixture 在每个用例前后清空四张表，不碰 `mewhelp_ch02`。
- `TEST_DATABASE_URL` 放 `.env`，不提交真实密码。

### 15.2 后端 TDD

- 工具 Schema：必填/枚举/limit 边界。
- mock：同 id 稳定、不同 id 有差异、返回字段完整。
- FAQ：命中“退货政策”；“邮费”返回空；`%`/`_` 被转义。
- 工单：写入 `tickets`、会话状态变“已转人工”、事务回滚不残留。
- Registry：参数校验、未知工具、超时、重试次数、结构化错误。
- turn-aware 裁剪：不拆 tool call/result，保留最近完整轮次。
- 聊天服务：无工具、有工具、工具失败、数据库提交失败、取消不落半轮；消息顺序与 tool_call_id 正确。
- API：SSE 事件顺序、`meta` 首帧、`tool running/done`、错误码、404/413/422。
- ch01 测试适配：移除 SessionStore 测试；售后提取与模型测试保留。

### 15.3 工具选择评估

`evals/tool_cases.jsonl`，用真实 DeepSeek 决策调用（temperature=0）执行，记录模型选中的工具/参数：

1. “订单 1001 的物流到哪了” → `query_logistics`
2. “帮我查一下订单 1001” → `query_order`
3. “商品 P200 还有货吗” → `query_product`
4. “退货政策是什么” → `query_faq`
5. “邮费是多少” → `query_faq`，执行结果 `found=false`（预期漏召回）
6. “我要投诉，帮我转人工” → `create_ticket`
7. “你好” → 无工具
8. “订单号我忘了，耳机坏了怎么办” → 无工具或 FAQ/澄清（记录实际选择）

目标：工具选择准确率 ≥ 90%，并如实记录漏召回与误选。脚本不把失败改写成通过。

### 15.4 浏览器验收

启动服务、执行 seed 后，用 Playwright 实测：

1. 问“订单 1001 的物流到哪了”：页面出现工具徽章 `物流查询`，最终回答引用 mock 物流结果。
2. 问“退货政策是什么”：徽章 `FAQ 查询`，回答来自种子 FAQ。
3. 问“邮费是多少”：徽章 `FAQ 查询`，工具无命中，助手如实说明未查到；记录为下一步升级项。

聊天页改造按 Vibe Coding 例外，不写 TDD/code review，但必须通过上述浏览器验证。

## 16. 聊天页契约（Vibe Coding）

- 移除前端自行生成 UUID 的逻辑；首轮发送 `conversation_id: null`，从 `meta` 接收数字 id 并保存。
- 新增 `tool` 事件处理：在 assistant 气泡内创建/更新工具徽章。
- 徽章显示工具中文名与状态：
  - `running`：进行中状态。
  - `done ok=true`：成功状态。
  - `done ok=false`：失败状态。
- 最终 token 继续在同一个 assistant 气泡中逐字渲染。
- 新对话清空数字 id、消息、徽章。
- 移动端保持现有布局。

## 17. 过程与交付

- 分支：`ch02-function-calling`，从 ch01 HEAD 创建；本地提交，不 push。
- 设计 spec：本文件。
- 开发留痕：`dev-notes/ch02.md`，每阶段即时追加四类信息：用户关键原话、关键产出、拒绝/纠偏、翻车与返工。
- 阶段：brainstorm 定稿、计划评审通过、每个任务完成、code review 结论、finish。
- 技术选型定死；若 SQLAlchemy async/aiomysql、DeepSeek tool calling 或 LangChain API 冲突，停下询问。
- 完结交付：seed/测试/评估命令、三问浏览器验收结果、`dev-notes/ch02.md` 路径。

## 18. 风险

- **DeepSeek tool calling**：`bind_tools`/`tool_calls` 行为需真实调用验证；失败停下，不换方案。
- **工具选择稳定性**：模型可能误选 query_order/query_logistics，或对“邮费”不调 FAQ；用 temperature=0 决策 + 评估集调 Prompt。
- **事务与流式**：长事务包含模型流式生成；单 worker + 会话锁下可控，多 worker 明确不支持。
- **上下文裁剪**：工具消息必须按轮次整体保留；实现后需专门测试。
- **MySQL 驱动认证**：aiomysql + caching_sha2_password 需要 cryptography；安装失败/认证失败即报告。
- **页面徽章**：Vibe Coding 不做后端式 TDD，但 SSE 契约必须由后端测试固定。
- **预期漏召回**：“邮费是多少”不是 bug，是下一章检索升级的输入；不得为了验收去 seed 一条邮费 FAQ。

## 19. 验收标准映射

| 验收标准 | 实现与证据 |
|---|---|
| 物流问题触发工具并作答 | `query_logistics` + SSE `tool` 事件 + 页面徽章；浏览器实测 |
| 退货政策 FAQ 命中 | `query_faq` SQL LIKE + 种子 FAQ；浏览器实测 |
| 邮费漏召回 | 无邮费 FAQ；`query_faq` found=false；记录 dev-notes 与评估结果 |
