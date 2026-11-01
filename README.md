# MewHelp 电商智能客服 · 第一章：纯对话

FastAPI + LangChain 的电商售后客服服务。本章支持 SSE 流式纯对话、内存多轮上下文、token 预算裁剪，以及独立的售后信息结构化提取。

## 环境

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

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
```

所有上游都按 OpenAI 兼容协议接入；切换 GPT/Claude 网关/DeepSeek/Ollama 时只改前三项。Ollama 无密钥时 `LLM_API_KEY` 填任意占位值（如 `ollama`）。

`.env` 已被 `.gitignore` 忽略，禁止提交真实密钥。

## 启动

```bash
uv sync
uv run uvicorn app.main:app --reload
```

服务默认监听 `http://127.0.0.1:8000`。

- 请在仓库根目录运行上述命令（`demo/` 路径为相对路径）。
- 缺少必要的 `.env` 键时服务会在启动时报错；生成式 API 文档见 `/docs` 或 `/openapi.json`；停止服务用 Ctrl+C。

## 聊天页面

启动后在浏览器打开：

```text
http://127.0.0.1:8000/
```

页面提供客服对话界面：消息气泡、SSE 逐字渲染、同页多轮上下文、`Enter` 发送、`Shift + Enter` 换行、回复中可点停止、新对话重置。只需启动服务，无需额外前端构建步骤。

## 接口

### 流式对话

`POST /api/chat/stream`

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  --data-binary @demo/chat-round1.json
```

事件：`meta` → `token*` → `done`；失败时为 `meta` → `error`。

- 流开始前的校验失败返回普通 HTTP JSON（不建立 SSE 流）：请求字段非法 → `422`；系统提示 + 当前消息超出 token 预算 → `413`。
- 仅流开始后的失败走 `meta` → `error`；错误码：`upstream_error`、`empty_response`、`context_budget`。

同一 `conversation_id` 的第二轮会自动带上第一轮历史：

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  --data-binary @demo/chat-round2.json
```

会话保存在进程内存，重启即丢，单 worker 有效。多轮上下文要求第一轮与第二轮打到同一个运行中的服务进程：先发第一轮再发第二轮；重启进程会丢失内存会话，单独发第二轮将没有前一轮上下文。

### 售后信息提取

`POST /api/after-sales/extract`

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

`expected_resolution` 是模型生成的自然语言，措辞可能随运行变化（上述为一次真实运行的示例）。提取失败返回 `502` JSON，含通用错误信息。

> 说明：以上命令使用 `--data-binary @file` 读取 `demo/` 下的 UTF-8 payload 文件。Windows Git Bash 下内联中文 `curl -d` 可能被终端转码导致 body 解析失败；文件方式能保证 UTF-8 原样发送。Linux/macOS 用户也可直接复用同样的文件式命令。

## 测试

```bash
uv run pytest -q
```

## Prompt 评估

```bash
uv run python -m evals.run_after_sales_eval
uv run python -m evals.run_chat_eval
```

评估会真实调用 `.env` 配置的上游。修改 Prompt 后必须重跑。

评估口径：
- 售后提取：12 条标注样例，检查解析、订单号、诉求类型、期望方案关键词；解析必须 100%，其余字段目标 ≥90%。
- 对话行为：6 条场景，做关键词 smoke check（必需行为/禁用话术），在配置的对话温度下运行；它不是语义等价或安全性的形式化证明。
- 提取模型固定 temperature=0，但 DeepSeek 结构化输出仍可能出现少量 run-to-run 波动；以 gate 和逐条输出为准。

## 已知限制

- 会话只保存在进程内存：重启丢失，单 worker 有效，没有 TTL/淘汰；不同 `conversation_id` 会无限增长。
- token 预算使用 LangChain 近似计数，默认约 4 字符/token，对中文会低估；`LLM_CONTEXT_TOKENS` 应视为带余量的近似预算。
- 对话评估是关键词 smoke test，不是安全证明；生产温度下结果可能波动。
- 本章不包含工具调用、Agent 循环、聊天页面、鉴权、限流、持久化会话和可观测性。
- DeepSeek 的 `function_calling` 已用真实调用验证；切换其他 OpenAI 兼容上游时需重跑评估。

## 本章范围

包含纯对话、SSE、Prompt 模板、售后提取、内存多轮上下文、token 裁剪；不包含工具调用、Agent、聊天页面、持久化会话、鉴权与限流。
