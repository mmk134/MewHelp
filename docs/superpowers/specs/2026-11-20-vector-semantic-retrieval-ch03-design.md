# 电商智能客服系统 · 第三章：知识库与向量语义检索设计

> 状态：待评审
> 日期：2026-11-20
> 分支：`ch03-vector-retrieval`（从 `ch02-function-calling` 末次提交 `9ef7d11` 创建）
> 建表权威定义：`sql/ch03ddl.sql`（用户提供，逐字段不改）

## 1. 背景与目标

第二章的 `query_faq` 走 MySQL `LIKE` 字面匹配：用户问「邮费是多少」而知识里只写「运费怎么算」时必然漏召回。本章把知识库从「关键词查表」升级成「向量语义检索」：

1. 离线把 Markdown 知识文档做结构感知切分，连同挖掘出的问答对写入知识库；
2. 原文落 MySQL `knowledge_chunks`（权威源），向量落 Milvus `knowledge` 集合，双写有状态、可按主键幂等重跑；
3. 在线把用户问题向量化，在 Milvus 取 Top-K，再回 MySQL 取原文作答；
4. `query_faq` 的入参出参契约保持不变，只换内部实现。

### 为什么这么做

- 换说法的问题（邮费/运费、退款几天到账/退款时效）字面匹配必然漏，dense 向量能按语义召回。
- 知识要能增量重建：文档改了、挖掘补了一批问答，都能重跑而不重复、不中断即残。
- 原文必须可溯源可修订，所以 MySQL 是权威源、Milvus 只存向量与指回主键的 id。

## 2. 范围

### 本章做

- Markdown 结构感知切分：标题层级建块、超长递归切、块间重叠裁到句号、大表格按行切且每块复制表头。
- 历史客服对话挖知识：命令行批处理，分批喂 LLM 抽问答对 → 暂存表 → 整体去重 → 入知识库。
- 落库结构：`category` / `questions` / `answer` 三字段拼文本做向量化；章节路径、内容类型、关键条款标记、前后块指针四类元数据只存不进向量。
- 双写落库：MySQL 先记 `pending`，Milvus 写入后回填 `vector_id` 并转 `done`；主键幂等、可断点续跑。
- 在线检索：`query_faq` 内部改为向量 Top-K + MySQL 回取原文，签名与返回结构不变。
- 评估集：换说法查询的召回评估（替代纯代码任务的 TDD 部分）。

### 本章不做

- 关键词召回、稀疏/混合检索、BM25、重排（rerank），本章只跑 dense 向量单路。
- 多模态、知识图谱、文档增量监听（不做文件 watch 或消息队列触发）。
- 内嵌定时调度器（APScheduler、celery beat）；定时任务只交付「可被计划任务调起的命令」。
- 知识管理后台、在线增删改 API。
- LangGraph / Langfuse 接入（本章无 Agent 循环、不做观测链路）。

## 3. 已确认的关键决策

| 决策 | 结论 | 来源 |
| --- | --- | --- |
| 实现路线 | 手写切分管线 + `pymilvus` 直连，不用 LangChain splitter / VectorStore | 用户选 A |
| 向量库部署 | Milvus Lite 本地库（`KNOWLEDGE_MILVUS_URI` 可换真 Milvus 地址(键名不用 `MILVUS_URI`:`pymilvus` 导入时会读 `.env` 的同名键并把它当服务端 URI)） | 用户确认 |
| 嵌入服务 | 硅基流动 OpenAI 兼容接口，`BAAI/bge-m3`，1024 维，已 L2 归一化 | 用户指定并给 key |
| 挖掘任务形态 | 一条命令能启动的离线 job，部署方式由用户决定 | 用户原话「搞命令能启动的job就行」 |
| 知识文档来源 | 用户提供的 `data/kb/*.md` 六篇真实文档 | 用户提供 |
| 运费数字冲突 | 保留文档原样：`product-faq`「未满收 10 元」与 `billing-shipping`「未满收 6 元」不统一；验收以 FAQ「运费怎么算」那条为准 | 用户选「保留冲突」 |
| 既有 `faq` 表 7 条 | **只迁与文档不冲突的 3 条**（退货政策/换货流程/发货时效）；保修/发票/客服时间/运费 4 条与 `data/kb` 直接矛盾，跳过并在命令输出里逐条打印跳过原因 | 用户确认（原为「一并入库」，读文档后改为带过滤） |
| 建表位置 | 沿用 `mewhelp_ch02` 库追加 `knowledge_chunks` / `qa_extraction_staging`，测试库 `mewhelp_ch02_test` 同步 | 用户确认 |
| 文档查询通道 | Context7 MCP（`mcp.context7.com` 的 streamable HTTP 端点；REST 端点在本机不可达） | 用户选「用 mcp 吧」 |
| 工作区隔离 | 在 `ch03-vector-retrieval` 分支原地开发，不用 git worktree | 沙箱工作区根固定为 `D:\code\MewHelp`，`.venv`/`.env`/`data` 都在这 |

## 4. 版本与文档事实

安装前用 Context7 MCP 核对过的事实（`scripts/context7_mcp.py` 可复现查询）：

- **pymilvus 3.0.3 / milvus-lite 3.2.2**：`uv pip install --dry-run` 解析通过（Python 3.12 / Windows，faiss-cpu 1.16.0 有 cp312 win_amd64 轮子）。
- **Milvus Lite 3.x**：`MilvusClient("./xxx.db")` 会在该路径建**目录**而非单文件（官方文档明确「`.db` suffix does not mean a single portable file」）；2.x 的库文件不能直接被 3.x 打开。→ `KNOWLEDGE_MILVUS_URI=./data/knowledge.db` 是一个目录，需 gitignore。
- **`MilvusClient` 关键签名**（Context7 `_autodocs/api-reference/milvus-client.md`）：
  - `create_collection(collection_name, dimension=None, primary_field_name="id", id_type="int", vector_field_name="vector", metric_type="COSINE", auto_id=False, schema=None, index_params=None, **kwargs)`
  - `search(collection_name, data=[[...]], limit=10, output_fields=None, search_params=None, anns_field=None, **kwargs) -> List[List[dict]]`，命中项含字段值加 `id`、`distance`
  - `insert(...) -> {"insert_count": int, "primary_keys": list}`
  - `prepare_index_params(...) -> IndexParams`，配合 `add_index(field_name, index_type, metric_type)`、`create_index`、`load_collection`
- **`upsert` 的硬约束**：主键 `auto_id=True` 时 upsert 直接报错（`UpsertAutoIDTrue`）。→ 集合必须 `auto_id=False`、主键由我们显式给（`str(chunk_id)`）。
- **BGE-M3（硅基流动）**：`POST {EMBEDDING_BASE_URL}/embeddings`，body `{"model": "BAAI/bge-m3", "input": [...]}`，返回 1024 维、L2 范数为 1 的向量；实测「邮费是多少」与「退货运费怎么算」余弦 0.729，单批 2 条约 700ms。
- **Context7 通道**：`https://context7.com/api/v1/...`（REST）本机超时；`https://mcp.context7.com/mcp`（MCP streamable HTTP，GET 返回 405）可达，`initialize` → `tools/list` → `tools/call` 正常，工具为 `resolve-library-id` 与 `query-docs`（参数是 `libraryId` + `query`）。

## 5. 架构

```
data/kb/*.md ──┐
faq 表 7 条 ───┼─→ 切分/组装 ─→ knowledge_chunks(MySQL, pending)
历史会话 ─→ LLM 抽取 ─→ qa_extraction_staging ─→ 去重 ─┘        │
                                                              ↓ 嵌入 BGE-M3
                                                   Milvus knowledge 集合
                                                              │ 回填 vector_id + done
用户问题 ─→ BGE-M3 嵌入 ─→ Milvus Top-K ─→ 按 chunk_id 回 MySQL 取原文 ─→ query_faq 返回
```

分层：

| 模块 | 职责 |
| --- | --- |
| `app/knowledge/chunker.py` | Markdown → 块（结构感知、递归切、重叠裁句号、表格复制表头） |
| `app/knowledge/loader.py` | 扫描 `data/kb`、读 `faq` 表、组装 `KnowledgeChunk`（category/questions/answer/元数据） |
| `app/knowledge/embedder.py` | 硅基流动 BGE-M3 客户端（OpenAI 兼容 `/embeddings`，批量） |
| `app/knowledge/milvus_store.py` | Milvus Lite 客户端封装：建集合、建索引、upsert、search |
| `app/knowledge/repository.py` | `knowledge_chunks` / `qa_extraction_staging` 仓储（自然键 upsert、按状态取批） |
| `app/knowledge/ingest.py` | 双写编排、断点续跑、回填状态 |
| `app/knowledge/mining.py` | 分批挖掘、LLM 抽取、暂存、整体去重入库 |
| `app/knowledge/retrieval.py` | 在线检索：问题嵌入 → Milvus → MySQL 回取 → 组装命中 |
| `scripts/build_knowledge.py` | 建库命令（文档 + faq 表） |
| `scripts/mine_chat_knowledge.py` | 挖掘命令 |

## 6. 数据库与配置

### 6.1 配置新增

`.env` / `.env.example`：

```dotenv
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_API_KEY=sk-xxx
EMBEDDING_DIMENSION=1024
KNOWLEDGE_MILVUS_URI=./data/knowledge.db
KB_DOCS_DIR=./data/kb
KB_CHUNK_MAX_CHARS=600
KB_CHUNK_OVERLAP_CHARS=80
KB_TABLE_ROWS_PER_CHUNK=6
KB_TOP_K=3
KB_MIN_SCORE=0.55
```

`Settings` 增加对应字段：`embedding_base_url`、`embedding_model`、`embedding_api_key: SecretStr`、`embedding_dimension: int = 1024`、`knowledge_milvus_uri: str`、`kb_docs_dir`、`kb_chunk_max_chars: int = Field(default=600, gt=0)`、`kb_chunk_overlap_chars: int = Field(default=80, ge=0)`、`kb_table_rows_per_chunk: int = Field(default=6, ge=1)`、`kb_top_k: int = Field(default=3, ge=1)`、`kb_min_score: float = Field(default=0.55, ge=0.0, le=1.0)`。校验：`kb_chunk_overlap_chars < kb_chunk_max_chars`，`embedding_dimension > 0`（仅由校验器兜底），`kb_top_k >= 1`（字段边界与校验器双保险）。

`KB_MIN_SCORE` 是召回闸门：低于该余弦值的命中丢弃，`found` 才有意义（否则任何问题都能返回垃圾）。**最终值 0.55**，由评估集校准（见 12.2）：扫描 `[0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60]`，在「没有任何正例丢掉 Top-1 且每条负例都被拒绝」的候选里取两侧 margin 最平衡的一档；最差负例 Top-1 为 0.4487、最弱正例 Top-1 为 0.6453，两者中点 0.5470，最近的扫描档位即 **0.55**（正例 margin +0.0953、负例 margin +0.1013）。0.60 同样满足门禁，但正例余量被压到 +0.0453，不如 0.55 平衡，故不取。

### 6.2 表结构

`sql/ch03ddl.sql` 原样执行，不改字段。要点：

- `knowledge_chunks`：`id` 自增主键（Milvus 主键用它派生）、`category`/`questions`/`answer` 进向量化文本、`section_path`/`content_type`/`is_key_clause`/`prev_chunk_id`/`next_chunk_id` 只存、`vector_id`、`vectorize_status ENUM('pending','done')`。
- `qa_extraction_staging`：`batch_no` 分批追溯、`source_ref` 溯源、`status ENUM('extracted','kept','discarded')`。
- 前后块指针是自引用外键，插入时先置 `NULL`，拿到 id 后再回填。

### 6.3 ORM 模型

`app/db/models.py` 追加 `KnowledgeChunk`、`QAExtractionStaging` 两个映射，`native_enum=True` 与 DDL 的中文/英文 ENUM 逐字对齐；`TINYINT(1)` 的 `is_key_clause` 映射为 `Boolean`（MySQL 侧仍是 `TINYINT(1)`，读写 0/1 等价）。**不改自动建表行为**：建表仍靠 `sql/ch03ddl.sql`。

## 7. 切分与组装

### 7.1 切分算法（`chunker.py`）

输入：一篇 Markdown 文本。输出：`list[SectionChunk]`。

1. **分块**：按行扫描，切成四类块——标题（`#`~`######`）、段落（连续非空且非标题非表格行）、表格（连续以 `|` 开头的行）、列表（连续以 `-`/`*`/数字点开头的行）。代码块整体当作一个段落块，内部不切。
2. **建树**：标题按层级压栈，得到每个块的标题路径。标题本身的文本进入路径，不进正文。
3. **叶子归组**：非标题块挂到最近标题下；只有子标题、自己没正文的标题不产块（避免空块）。
4. **单块不超限**：一节内所有块字数之和 `<= KB_CHUNK_MAX_CHARS` → 合并成一个 chunk，正文用空行连接。
5. **超长递归切**：
   - 多块超限 → 贪心累加块，加入下一块会超限就收一块；
   - 单块本身超限 → 按句号类标点（`。！？；!?;`）切句后同样贪心累加；
   - 单句仍超限 → 按 `KB_CHUNK_MAX_CHARS` 硬切并记 warn（最后手段，验收另查是否出现）。
6. **块间重叠裁句号**：切出下一块时，从上一块尾部取不超过 `KB_CHUNK_OVERLAP_CHARS` 的片段，**再把这个片段向前推到最近的句子起点**（跳过不完整的半句），作为新块前缀；找不到句界则不加重叠（宁可无重叠也不留半截话）。
7. **表格**：
   - 表格块整体不参与段落合并：表头（含分隔行）单独保留；
   - 行数 `> KB_TABLE_ROWS_PER_CHUNK` 时按行切分，**每块都复制表头两行**；
   - 表格块正文以 `表：<所在标题>` 起头，再接表头与本次行；
   - 表格切块不加重叠（行级重复会误导）。
8. 输出 `SectionChunk`：`heading_path: list[str]`、`text`、`is_table: bool`、`table_header: str | None`。

### 7.2 组装成知识记录（`loader.py`）

| 来源 | `category` | `questions` | `answer` | `content_type` |
| --- | --- | --- | --- | --- |
| Markdown 叶子节（FAQ 类文档） | 上级标题路径 `A > B` | 叶子标题（本身是问句） | 块正文 | `faq` |
| Markdown 叶子节（政策/手册/规格） | 上级标题路径 | 叶子标题 | 块正文 | `policy` / `manual` / `spec` |
| `faq` 表行 | `row.category` | `row.question` | `row.answer` | `faq` || 挖出的问答对 | `历史对话挖掘` | LLM 抽出的问法 | LLM 抽出的答案 | `mined` |

- 挖出的问答对 `section_path = "历史对话挖掘"`，不带批次号：否则换个批次号就绕开自然键，同一问题会重复入库；批次追溯留在 `qa_extraction_staging.batch_no`。

- `section_path`：`" > ".join(heading_path)`；无标题时用文档名。**同一叶子节切出多块时（表格按行切、超长递归切），第 i 块的 `section_path` 追加 `#i`（i≥2 才加，第 1 块不加）**，例如 `售后手册 > 常见问题处理时限 #2`。原因：`(content_type, section_path, questions)` 是自然键，兄弟块若共用同一 `section_path` 与同一 `questions`，后一块会把前一块覆盖掉（大表格 12 行会被吃成 6 行）。`questions` 保持干净的叶子标题，不掺序号——它要进向量化文本、还要作为 `matches[].question` 回给模型。
- `section_path` 同时是「按来源清理」的锚点：文档块以该文档 h1 标题开头，`faq` 表行以 `FAQ 表 >` 开头，挖出的问答对以 `历史对话挖掘` 开头。
- `content_type` 由文件名映射：`returns-policy.md→policy`、`billing-shipping.md→policy`、`member-benefits.md→policy`、`product-faq.md→faq`、`product-specs.md→spec`、`after-sales-manual.md→manual`，未列出的按 `manual` 兜底。
- **`faq` 表行的冲突过滤**：`FAQ_SKIP_RULES`（问法 → 跳过原因）显式写死 4 条——`商品保修多久？`（文档明确 12 个月，seed 只说“不同商品”）、`发票怎么开？`（文档为收货后 30 天内申请）、`客服服务时间是什么？`（文档 9:00–22:00）、`运费怎么算？`（文档满 99 包邮/未满 10 元）。命中即跳过并打印 `SKIP faq#<id> <问法> → <原因>`；其余 3 条（退货政策/换货流程/发货时效）照常迁入。这是数据不是逻辑，README 与评估脚本引用同一份常量。
- `is_key_clause`：正文命中关键词表（`运费`/`邮费`/`保修`/`退货`/`退款`/`时效`/`时限`/`不支持`/`除外`/`价保`/`赔付`/`责任`）任一即为 1，否则 0。纯规则、可测、不看 LLM 脸色。规则实现为 `app.knowledge.loader.is_key_clause(answer)`，文档块、`faq` 表行与挖出的问答对（见 §10）**共用同一个规则**。
- **向量化文本**：`f"{category}\n{questions}\n{answer}"`（固定格式，评估与重建都依赖它）。

## 8. 双写落库（`ingest.py`）

### 8.1 状态机

```
        ┌──────────────── 重跑/resume ───────────────┐
        ↓                                            │
  MySQL insert/update (status=pending) ──嵌入──> Milvus upsert ──回填──> MySQL (vector_id, status=done)
        │                                            │
        └──────── 中断点(进程被杀/网络断) ────────────┘
```

1. **先落原文**：按自然键 `(content_type, section_path, questions)` 查重——存在则更新 `answer`/元数据并把状态重置为 `pending`（正文变了要重新向量化），不存在则插入 `pending`；提交。
2. **回填指针**：同一文档内按顺序把 `prev_chunk_id`/`next_chunk_id` 写回；提交。
3. **再向量化**：`SELECT ... WHERE vectorize_status='pending'` 按批（默认 16 条）取；批量调嵌入接口；`upsert` 到 Milvus（主键 `str(chunk_id)`）；回填 `vector_id` 与 `status='done'`；提交。

### 8.2 幂等与断点

- **主键幂等**：Milvus 主键 = `str(chunk_id)`，重复写入用 `upsert` 收敛为一条；MySQL 侧靠自然键查重，重跑不会翻倍。
- **断点续跑**：任何时刻中断，MySQL 里留下的是 `pending` 行（Milvus 可能已写、可能没写）。重跑时：
  - 已 `pending` 的行直接进向量化批次（**不需要重新切分文档**，这是验收 2 的核心路径）；
  - 已 `done` 的行跳过；
  - Milvus 写了但 MySQL 没回填的（极小窗口）→ 该行仍 `pending`，`upsert` 同主键覆盖，不产生重复向量。
- `build_knowledge` 命令默认幂等重跑；`--only-pending` 只补漏向量化的块（验收 2 演示用）。
- `--simulate-crash-after N`：仅演示/测试用，嵌入 N 批后主动抛错退出，用来制造「中途被杀」的现场。
- **按来源清理（默认开）**：重建某个来源时，该来源产出的自然键集合与库里已有的比对，**库里属于该来源、但本次不再产出的行删除**（先删 Milvus 向量再删行）。来源以 `section_path` 前缀识别：每个文档用它的 h1 标题、`faq` 表行用 `FAQ 表`、挖掘用 `历史对话挖掘`。没有这一步，章节标题改名或切分参数调整后会留下永远检索得到的僵尸块。
- **挖掘是增量生产者，永不触发按来源清理**：`mining.py` 入 `knowledge_chunks` 时固定调用 `ingest_records(..., prune=False)`，因此**旧的挖掘行不会被自动 prune**（同一来源若走默认 prune，会把上一次挖到的数据删掉）。陈旧挖掘行由去重阶段（与已有 `questions` 的精确/余弦比较）以及需要全量重挖时的 `--recreate-collection` 处理；按来源清理这条路径服务的是文档/`faq` 的全量重建。
- **`--recreate-collection` 的完整语义**：删集合 → 把所有 `knowledge_chunks` 行重置为 `vectorize_status='pending'`、`vector_id=NULL` → 重新嵌入回填。只删集合不重置状态会让一批 `done` 行永远没有向量（`--only-pending` 也捞不到），这是必须堵死的坑。命令实现上先解析/校验本次 `--docs` 与 `faq` 输入，**再**删集合与重置，避免坏路径先把库清空。
- **验收 2 的计数口径**：`done` 行数 == 总行数，且 `SELECT COUNT(*) FROM knowledge_chunks WHERE vector_id IS NULL` 为 0，且 Milvus 集合 `num_entities` == 总行数。三个数一起看，避免只对上其中一个。

### 8.3 Milvus 集合

- 集合名 `knowledge`（与 DDL 的注释一致）。
- Schema：`id VARCHAR(64)` 主键 `auto_id=False`、`vector FLOAT_VECTOR(dim=EMBEDDING_DIMENSION)`、`chunk_id INT64`、`content_type VARCHAR(32)`。
- 索引：`AUTOINDEX` + `metric_type=COSINE`（向量已归一化，COSINE 与 IP 排序等价，取 COSINE 便于解释）。
- 检索返回 `chunk_id`，其余字段一律回 MySQL 取——Milvus 不承担原文职责。
- 集合已存在且维度不符时：报明确错误并提示重建（`--recreate-collection`），不静默改 schema。错误信息本身写明集合名、库里现有维度与期望维度，并直接点名恢复参数 `--recreate-collection`。
- **`num_entities` 口径**：Milvus Lite 的 `num_entities` 读取的是集合统计，验收脚本用 `client.query(count(*))` 或 `get_collection_stats` 拿实时行数，二者以实跑为准（安装后先自检确认哪个可用）。

## 9. 在线检索（`retrieval.py`）与 `query_faq`

```python
async def query_faq(query: str, limit: int = 3) -> dict
```

- **入参**：`QueryFAQInput`（`query: str`、`limit: int = 3, ge=1, le=5`）不变。
- **出参**：`{"found": bool, "matches": [{"question": str, "answer": str, "category": str}]}` 不变。`matches` 顺序即相似度降序。
- **内部**：`query.strip()` 空 → `{"found": False, "matches": []}`；否则嵌入 → Milvus `search(limit=limit)` → 过滤 `distance < KB_MIN_SCORE` → 按 `chunk_id` 批量查 MySQL → 组装。MySQL 里查不到的向量（脏数据）跳过并记 warn。
- **失败语义**：嵌入或 Milvus 不可用 → 抛异常，由既有工具注册表统一转成 `ok=false` + `{"type": "execution"}`，不吞成 `found=false`（否则「查不到」和「坏了」分不清）。
- **构造方式**：`build_faq_tool(session_factory, settings=None, knowledge_service=None)`，`knowledge_service` 默认按 settings 惰性构造（第一次调用才连 Milvus），测试注入假实现。`build_default_registry` 签名不变。
- **进程级单例**：聊天每轮都会重建注册表，不能每轮重连 Milvus / 重建 HTTP 客户端。新增 `app/knowledge/service.py` 的 `get_knowledge_service(settings)`（模块级 `lru_cache`，与 `get_engine` 同风格）与 `reset_knowledge_service()`（测试用），失败即抛，不缓存半成品。
- **Prompt 同步**：`AGENT_SYSTEM_PROMPT_TEMPLATE` 里「query_faq 使用用户原话关键词，不要自行替换同义词」这条是为字面匹配写的，改造后改成「直接用用户原话描述的问题查询即可，无需自行改写」；`evals/tool_cases.jsonl` 的 FAQ 用例断言随之调整（见 12.2）。
- **控制决策（最终评审补充）**：
  - **(a) 冲突知识的回答优先级**：最终评审要求在 agent system prompt 增加一条「多条知识冲突时以工具结果 `category` 含「FAQ」的条目为准，只按该条目的数字作答」。已知局限：从 `faq` 表迁移过来的行 `category` 是原表的 `售后`/`发票`/`物流`/`服务`，不含「FAQ」，因此这条规则不覆盖这些迁移行（它们与文档冲突的 4 条已在建库时被 `FAQ_SKIP_RULES` 跳过，当前无实际冲突）。
  - **(b) `KB_TOP_K` 的作用域**：`KB_TOP_K` 只决定检索器（`KnowledgeRetriever`）不带 `limit` 时的默认返回条数，是「默认值」而非在线上限；工具路径的条数由冻结的 `QueryFAQInput.limit`（1–5，默认 3）约束，`query_faq` 契约本章不改。因此 `KB_TOP_K` 不是工具侧的在线 cap，不能靠调它来限制工具返回条数。

## 10. 历史对话挖知识（`mining.py` + `mine_chat_knowledge.py`）

1. **取会话**：读 `conversations` + `messages`，只取「user + 后续 assistant 且 assistant 无 tool_calls 或含最终回答」的完整轮次；退化会话（只有问没有答）跳过。
2. **分批**：`--batch-size`（默认 5）个会话为一批，`batch_no = f"{YYYYMMDD}-{批次序号:03d}"`；同一天重跑同批次号，便于按批追溯与跳过。
3. **LLM 抽取**：每批一次调用（`build_chat_model(settings, temperature=0)`），prompt 要求只输出 JSON 数组 `[{"question": ..., "answer": ...}]`，只抽对话里**明确问过且明确答过**的内容，不改写、不补充、不脑补；答案必须能在对话里找到依据。用 pydantic 校验，校验失败重试 1 次，仍失败则整批跳过并记 warn（不写脏数据）。
4. **进暂存表**：`qa_extraction_staging(status='extracted')`，带 `batch_no` 与 `source_ref="conversation:<id>"`。
5. **整体去重**（全部批次跑完后统一做，不边抽边入库）：
   - 文本层：问法归一化（去空白、去标点、转小写）后精确重复 → `discarded`；
   - 语义层：与「已保留项 + 知识库已有 questions」做嵌入余弦比较，`>= 0.92` 判近似重复 → `discarded`（阈值写成常量并在评估集上调）；
   - 保留项 → 走同一套双写入库，`status='kept'`。入 `knowledge_chunks` 时与其他来源一致：`is_key_clause` 用 `answer` 文本跑 §7.2 的关键词规则（`app.knowledge.loader.is_key_clause`），不再硬编码为 0。
6. **幂等**：`staging` 按 `(batch_no, question)` 查重，重跑不重复插入；入库仍靠自然键查重。

## 11. 命令与运行形态

```bash
# 建库（文档 + faq 表）：幂等，可断点重跑
uv run python scripts/build_knowledge.py --docs data/kb

# 只补漏向量化的块（验收 2）
uv run python scripts/build_knowledge.py --only-pending

# 挖掘历史对话（分批 → 暂存 → 去重 → 入库）
uv run python scripts/mine_chat_knowledge.py --batch-size 5

# 换说法查询召回评估
uv run python -m evals.run_kb_eval
```

定时执行由外部计划任务负责，README 给出 Windows 计划任务与 cron 两种示例，进程内不装调度器：

```powershell
schtasks /Create /SC DAILY /TN "MewHelpKB" /TR "uv run python scripts/mine_chat_knowledge.py" /ST 03:00
```

**网络与依赖**：本机直连 `pypi.org` 很慢（拉单个包可超时），依赖安装用清华镜像：

```bash
UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple uv add pymilvus milvus-lite
```

仓库里的 `uv.toml` 不改（保持 `pypi.org` 为默认），镜像只作为本地命令的环境变量，README 里写清楚，避免把个人网络环境固化进仓库。DeepSeek 与硅基流动接口在本机可达。

## 12. 测试与评估

普通可单测代码走 TDD（红 → 绿）。不是可单测代码的部分（切分质量、挖掘 prompt、召回效果）用标注样例/评估集验证。

### 12.1 单元与集成测试（pytest）

| 文件 | 覆盖 |
| --- | --- |
| `tests/test_chunker.py` | 标题层级成块、超长递归切、重叠从句子起点开始、表格每块复制表头、单句超长兜底、无正文标题不产块 |
| `tests/test_knowledge_loader.py` | questions/category/section_path/content_type/is_key_clause 组装规则、faq 表映射、向量化文本格式 |
| `tests/test_embedder.py` | 批量请求体、超长批切片、HTTP 错误透传、空输入短路（用 monkeypatch 假 HTTP，不打真实网络） |
| `tests/test_milvus_store.py` | **真 Milvus Lite**（临时目录建库）建集合、upsert 幂等（同主键两次只有一条）、COSINE 检索排序、维度不符报错 |
| `tests/test_knowledge_repository.py` | 自然键 upsert（存在则更新并重置 pending）、按状态取批、指针回填、staging 查重 |
| `tests/test_ingest.py` | 先 pending 后 done、回填 vector_id、模拟中断后只补漏的块、已 done 不重写 |
| `tests/test_mining.py` | 完整轮次提取、LLM 返回非法 JSON 重试后跳过、暂存写入、文本去重与语义去重标记 |
| `tests/test_business_tools.py`（改） | `query_faq` 契约不变：空 query、阈值过滤、MySQL 回取、found 语义；用假检索服务 |
| `tests/test_tool_registry.py`（改） | 注入假知识服务后注册表工厂签名不变 |

测试环境要求：Milvus 测试用 `tmp_path` 独立库目录，用例结束关闭客户端（Milvus Lite 单进程文件锁，不能并发共享同一目录）；`clean_db` 增加清理 `knowledge_chunks` 与 `qa_extraction_staging`，清 `knowledge_chunks` 前先把 `prev_chunk_id`/`next_chunk_id` 全部置 `NULL`，避免自引用外键在整表删除时报警。

### 12.2 召回评估（替代纯代码任务里的 TDD 验证）

`evals/kb_cases.jsonl`：每条 `{"id", "query", "expect_any": [...], "expect_section": "...", "expect_found": true}`。至少覆盖：

| 用例 | exp_query | 期望命中 |
| --- | --- | --- |
| 邮费是多少 | 换说法（字面不同） | `product-faq`「运费怎么算」 |
| 寄一单要多少运费 | 近义改写 | 运费说明（`product-faq`「运费怎么算」；收紧后不含 billing 的 6 元章节） |
| 退款几天能到账 | 语义（文档只说时效无天数） | `returns-policy`「退款时效」 |
| 猫窝能扔洗衣机吗 | 换说法 | `product-faq`「猫窝是否可以机洗」 |
| 喂食器断电了还喂吗 | 换说法 | `product-specs`「自动喂食器 基础版」断电应对 |
| 运费谁出 | 语义 | `returns-policy`「退换货运费承担」 |
| 保修多久 | 语义 | 保修说明 |
| 发票能补开吗 | 语义 | `billing-shipping`「开票时效」 |

**命中判定（唯一口径，评估脚本按这个实现）**：一条命中的 `section_path` 小写包含 `expect_section`（小写、子串即可，`#2` 这类分块后缀不影响），或 `answer` 命中 `expect_any` 中任一关键词 —— 任一成立即为命中。`Top-1` = 第 1 条命中判定为真；`Top-3` = 前 3 条中任一为真。多块文档按块计，不按文档去重（同一节切出的兄弟块算不同命中）。

**负例**（同样进 `kb_cases.jsonl`，`expect_found: false`）：`今天天气怎么样`、`帮我写一首诗`、`你有女朋友吗` 这类与商品/售后无关的问题，必须 `found=false`。只靠正例无法验证 `KB_MIN_SCORE` 真能挡垃圾，正负两端一起扫：跑 `0.20/0.25/0.30/0.35/0.40/0.45/0.50/0.55/0.60` 九档，候选值里取「没有任何正例丢掉 Top-1 且每条负例都被拒绝」前提下**两侧 margin 最平衡**的一档写回 `KB_MIN_SCORE` 与本文档。按此规则：最差负例 Top-1 = 0.4487、最弱正例 Top-1 = 0.6453，中点 0.5470 → 最近档位 **0.55**（正例 margin +0.0953、负例 margin +0.1013）。0.60 也满足「正例不掉 Top-1 + 负例全拒绝」，但正例 margin 只剩 +0.0453，不够平衡，故不取。`kb_fee_rephrase` 的 `expect_section` 收紧为 `商品与购物 FAQ > 运费怎么算`，避免 6 元说法所在的 `开票与配送 > 运费与包邮` 章节也满足该用例。

**校准语料口径（重要）**：以上 Top-1/Top-3 与阈值是在 **55 块文档语料**（`data/kb` 六篇 + `faq` 表 3 条）上测的。跑过挖掘后新增的 `content_type='mined'` 块会参与排序：实测加入 3 条 mined 行后，一条 mined「邮费是多少」块把 `退换货运费承担` 挤出 Top-3，Top-3 降到 7/8、门禁 FAIL。结论：**mined 知识会改变召回排名**；召回门禁只对文档语料基线可复现，挖掘入库后必须重跑评估，必要时重新校准阈值或调整 mined 知识的入库策略（本章不做自动重校准）。

`evals/run_kb_eval.py`：真实 SiliconFlow + 真实 Milvus Lite 跑一遍，打印每条 `query / score / 命中块 section_path / 判定`，汇总 Top-1、Top-3 与负例通过率，门禁 `Top-1 >= 0.75 且 Top-3 >= 0.90 且负例全部 found=false`；阈值扫描结果一并打印。评估必须真跑，不能只打印不看。

`evals/tool_cases.jsonl` 的 `faq_shipping_fee_miss` 用例要改：第二章断言 `found=false` 以证明字面漏召回，本章这是**必须被修好的缺陷**，断言改为 `selected=query_faq` 且 `found=true`、命中内容含「运费」；`evals/run_tool_eval.py` 的 `faq_miss_held` 门禁同步改为 `faq_hit_held`。

### 12.3 挖掘标注样例（替代挖掘任务的 TDD）

挖掘是纯 Prompt 任务，TDD 换成标注样例：`evals/mining_cases.jsonl`，每条 `{"id", "transcript": [{"role","content"}...], "must_extract": ["问法"], "must_not_extract": ["不该抽的问法"]}`，4 条覆盖：一轮明确问答、多轮追问合并成一问、只问没答（必须抽不出）、闲聊（必须抽不出）。

`evals/run_mining_eval.py` 用真实 DeepSeek 跑，门禁三条同时成立：

1. `must_extract` 里的问法全部被抽出（归一化后子串匹配）；
2. `must_not_extract` 一个都没出现；
3. **不凭空编造**：每条抽出的 `answer` 必须能在该条 transcript 里找到长度 ≥ 6 的连续片段（归一化后），找不到即判失败并打印该问答对。

### 12.4 验收演示

1. **换说法召回**：建库后对「邮费是多少」跑检索，打印 Top-3 与 score，Top-1 命中 `product-faq > 运费怎么算`；再用真实聊天接口追问一轮，回答里给出满 99 包邮/未满 10 元。
2. **中断重跑**：`build_knowledge --simulate-crash-after 2` → 查 `SELECT COUNT(*) FROM knowledge_chunks WHERE vectorize_status='pending'` 得到漏块数 → `build_knowledge --only-pending` → 再查 pending=0、done 总数与块总数一致、`vector_id` 全部非空、Milvus 条数与 done 数一致。

## 13. 错误处理

| 场景 | 行为 |
| --- | --- |
| 嵌入接口超时/5xx | 重试 2 次（指数退避），仍失败则整批不提交，行保持 `pending`，命令非零退出 |
| Milvus 写入失败 | 不回填，行保持 `pending`；重跑补写 |
| Milvus 集合维度不符 | 错误信息写明集合名、现有/期望维度并直接给出 `--recreate-collection`，不静默改 schema |
| 文档解析出空块 | 跳过并 warn，不让空 answer 进库 |
| `data/kb` 为空/不存在 | 命令报错退出，不静默建空库 |
| 挖掘 LLM 返回非法 JSON | 重试 1 次，仍失败跳过该批并 warn，已抽批次照常入暂存 |
| 检索时 Milvus 不可用 | 工具层抛异常转 `ok=false`，不伪装成「没查到」 |
| `KB_MIN_SCORE` 过滤后为空 | `found=false` + `matches=[]`（正常业务结果） |

## 14. 风险

| 风险 | 处置 |
| --- | --- |
| pymilvus 3.0.x 是新的 major，文档多是 2.6/master | 安装后先跑 API 自检脚本（建集合/插入/检索）再写业务；接口以实跑为准，Context7 结论记入 dev-notes |
| Milvus Lite 单进程文件锁 | 测试与命令不并发；命令结束 `close()`；测试用独立 tmp 目录 |
| `.db` 实际是目录 | `data/*.db/` 进 gitignore |
| 运费 10/6 元冲突 | 保留原样，评估以 FAQ 那条为准，README 写明这是有意保留的文档矛盾 |
| 嵌入服务依赖外网 | 单批 16 条、失败重试；`--only-pending` 可续跑；评估前先跑一次连通性自检 |
| 「邮费」字面恰好出现在 FAQ 里（`邮费即运费`） | 该条不再是字面漏召回的证据；评估另设 3 条纯换说法用例（洗衣机/断电/几天到账）证明语义召回 |
| 阈值 `KB_MIN_SCORE` 过严导致漏召回 | 用评估集灵敏度扫描定值，写回文档 |
| 挖掘 prompt 抽出不存在的问答 | prompt 明确「只抽对话里有的」+ 标注样例评分；不合格批次展示在评估输出里 |

## 15. 验收标准映射

| 验收 | 落点 |
| --- | --- |
| 「邮费是多少」能召回运费说明并答对 | 12.2 评估 Top-1 用例 + 12.3 演示 1（检索 Top-3 打印 + 聊天接口回答） |
| 中断后重跑补齐漏向量化的块 | 8.2 断点续跑 + 12.3 演示 2（pending→0、vector_id 全非空、Milvus 条数一致） |

## 16. 过程与交付

- 全程 Superpowers：brainstorm（本文档） → writing-plans → 逐任务 TDD（纯数据/纯 Prompt 任务换成标注样例与评估集） → code review → finish。
- `dev-notes/ch03.md` 每阶段即时追记四要素（关键原话、关键产出、拒绝/纠偏、翻车与返工），不收尾补记。
- 交付物：功能演示命令、测试与评估结果、`dev-notes/ch03.md` 路径、README 第三章说明。
