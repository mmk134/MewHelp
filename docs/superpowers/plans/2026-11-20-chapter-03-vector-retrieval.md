# Chapter 3 Vector Semantic Retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `query_faq` 的内部实现从 MySQL 关键词查表换成 BGE-M3 + Milvus 的 dense 向量检索，同时建起一条可幂等重跑、可断点续跑的知识库建库与挖掘流水线。

**Architecture:** 手写 Markdown 切分管线产出知识记录，原文落 MySQL `knowledge_chunks`（权威源，带 `vectorize_status`），向量落 Milvus Lite `knowledge` 集合（主键 `str(chunk_id)`）。在线检索只走 dense 单路：问题嵌入 → Milvus Top-K → 按 `chunk_id` 回 MySQL 取原文。工具签名与返回结构保持不变，检索实现藏在工具内部。

**Tech Stack:** Python 3.12 / FastAPI / SQLAlchemy 2.1 async + aiomysql / LangChain 1.4.7（仅复用既有 `build_chat_model`）/ pymilvus 3.0.3 + milvus-lite 3.2.2 / 硅基流动 BGE-M3 HTTP 嵌入 / pytest + pytest-asyncio

**Spec:** `docs/superpowers/specs/2026-11-20-vector-semantic-retrieval-ch03-design.md`

## Global Constraints

- 分支 `ch03-vector-retrieval`；所有命令在仓库根目录 `D:\code\MewHelp` 执行。
- `sql/ch03ddl.sql` 是建表权威定义，**一个字段都不改**；应用不自动建表。
- 库：开发 `mewhelp_ch02`，测试 `mewhelp_ch02_test`（两者都要执行 `sql/ch03ddl.sql`）。
- 依赖版本锁死：`pymilvus==3.0.3`、`milvus-lite==3.2.2`、`httpx==0.28.1`。
- 依赖安装走镜像：`$env:UV_INDEX_URL='https://pypi.tuna.tsinghua.edu.cn/simple'`、`$env:UV_CACHE_DIR='<repo>/.uv-cache'`；`uv.toml` 不改。
- `.env` 已被 gitignore；`EMBEDDING_API_KEY` 只能进 `.env`，任何输出、日志、dev-notes、测试断言里都不许出现明文密钥。
- 向量化文本固定为 `f"{category}\n{questions}\n{answer}"`。
- Milvus Lite 3.x 的 `KNOWLEDGE_MILVUS_URI=./data/knowledge.db` 是**目录**；`data/*.db/` 与 `.uv-cache/` 进 `.gitignore`。
- 集合 `knowledge`：`id VARCHAR(64)` 主键 `auto_id=False`、`vector FLOAT_VECTOR(dim=1024)`、`chunk_id INT64`、`content_type VARCHAR(32)`、索引 `AUTOINDEX` + `COSINE`。
- `query_faq` 入参 `QueryFAQInput(query, limit=3)` 与出参 `{"found": bool, "matches": [{question, answer, category}]}` 不变；`matches` 按相似度降序。
- 本章只跑 dense 单路：不引入关键词召回、稀疏/混合检索、rerank。
- 每个任务结束必须 `uv run pytest -q` 全绿再提交；提交信息用 Conventional Commits。

## File Structure

| 文件 | 职责 |
| --- | --- |
| `app/knowledge/models.py` | 纯数据结构：`SectionChunk` / `KnowledgeRecord` / `VectorHit` / `RetrievedChunk` / `IngestReport` |
| `app/knowledge/chunker.py` | Markdown → `SectionChunk`（标题树、递归切、重叠裁句号、表格复制表头） |
| `app/knowledge/loader.py` | 文档/`faq` 表 → `KnowledgeRecord`；向量化文本；关键条款规则；FAQ 冲突过滤 |
| `app/knowledge/embedder.py` | 硅基流动 `/embeddings` 异步客户端（批量、重试、维度校验） |
| `app/knowledge/milvus_store.py` | Milvus Lite 同步客户端封装（建集合、upsert、search、count、recreate） |
| `app/knowledge/repository.py` | `knowledge_chunks`（自然键 upsert、指针、按状态取批、清理）与 `qa_extraction_staging` 仓储 |
| `app/knowledge/ingest.py` | 双写编排：先 MySQL `pending` → Milvus upsert → 回填 `vector_id`/`done`；断点续跑；按来源清理 |
| `app/knowledge/mining.py` | 历史会话分批 → LLM 抽问答对 → 暂存表 → 整体去重 → 入库 |
| `app/knowledge/retrieval.py` | 在线检索：嵌入 → Milvus → MySQL 回取 |
| `app/knowledge/service.py` | 进程级单例，把 embedder/store/retriever 打包给工具层 |
| `app/tools/business.py` | 改 `build_faq_tool`，签名追加可选注入 |
| `app/prompts.py` | 去掉「不要替换同义词」的字面匹配指令 |
| `scripts/build_knowledge.py` | 建库命令 |
| `scripts/mine_chat_knowledge.py` | 挖掘命令 |
| `evals/kb_cases.jsonl` + `evals/run_kb_eval.py` | 召回评估（含负例、阈值扫描） |
| `evals/mining_cases.jsonl` + `evals/run_mining_eval.py` | 挖掘标注样例评估 |

## Review Focus

最可能让使用者踩坑、且 spec 没逐条写成测试的行为。每条都在下表任务里有对应测试。

1. **首次建库/空库**：`query_faq` 在 Milvus 还没有 `knowledge` 集合、或集合为空时必须返回 `found=false`，不能抛异常把聊天流打断 → Task 9。
2. **只有一级标题的文档**：`# 标题` 后直接正文，`category` 没有上级，必须回落到 h1 标题而不是空字符串 → Task 5。
3. **表格缺分隔行/表头不对齐**：不崩、按普通段落处理并 warn，不产出半截表格 → Task 4。
4. **无标点的超长文本**：单句超限时硬切并 warn，不能静默丢弃内容 → Task 4。
5. **嵌入返回维度与配置不符**：必须报错，不能把错维向量写进 Milvus → Task 3。
6. **两个建库进程同时跑**：Milvus Lite 是单进程文件锁，第二个必须报出可读错误而不是损坏库 → Task 2。

---

### Task 1: 依赖、配置、DDL 落地与 ORM 模型

**Files:**
- Modify: `pyproject.toml`（依赖）
- Modify: `app/config.py`
- Modify: `app/db/models.py`
- Modify: `tests/conftest.py`
- Modify: `tests/test_config.py`
- Modify: `.env.example`、`.gitignore`
- Create: `tests/test_kb_models.py`
- Apply: `sql/ch03ddl.sql` 到 `mewhelp_ch02` 与 `mewhelp_ch02_test`

**Interfaces:**
- Consumes: 既有 `Settings`、`Base`。
- Produces: `Settings` 新字段 `embedding_base_url: str`、`embedding_model: str`、`embedding_api_key: SecretStr`、`embedding_dimension: int = 1024`、`knowledge_milvus_uri: str`、`kb_docs_dir: str`、`kb_chunk_max_chars: int = 600`、`kb_chunk_overlap_chars: int = 80`、`kb_table_rows_per_chunk: int = 6`、`kb_top_k: int = 3`、`kb_min_score: float = 0.35`；ORM 类 `KnowledgeChunk`、`QAExtractionStaging`。

- [ ] **Step 1: 装依赖并核对版本**

```powershell
$env:UV_INDEX_URL='https://pypi.tuna.tsinghua.edu.cn/simple'; $env:UV_CACHE_DIR="$PWD\.uv-cache"
uv add pymilvus==3.0.3 milvus-lite==3.2.2 httpx==0.28.1
uv run python -c "import pymilvus, milvus_lite, httpx; print(pymilvus.__version__, milvus_lite.__version__ if hasattr(milvus_lite,'__version__') else 'lite', httpx.__version__)"
```

Expected: 打印 `3.0.3 ... 0.28.1`。**若 `milvus-lite` 落版本与 spec 不符或导入失败，STOP 并报告实际错误，不得改版本。**

- [ ] **Step 2: DDL 落地并确认两张表存在**

```powershell
& 'D:\MySQL\MySQL Server 8.0\bin\mysql.exe' -uroot -p123456 --default-character-set=utf8mb4 mewhelp_ch02 < sql/ch03ddl.sql
& 'D:\MySQL\MySQL Server 8.0\bin\mysql.exe' -uroot -p123456 --default-character-set=utf8mb4 mewhelp_ch02_test < sql/ch03ddl.sql
& 'D:\MySQL\MySQL Server 8.0\bin\mysql.exe' -uroot -p123456 -e "USE mewhelp_ch02; SHOW TABLES; USE mewhelp_ch02_test; SHOW TABLES;"
```

Expected: 两个库各列出 `knowledge_chunks` 与 `qa_extraction_staging`。

- [ ] **Step 3: 写失败的配置测试**

在 `tests/test_config.py` 追加：

```python
def test_kb_settings_defaults_and_validation():
    settings = Settings(
        _env_file=None,
        llm_base_url="http://test.local/v1", llm_model="m", llm_api_key="k",
        database_url="mysql+aiomysql://u:p@127.0.0.1:3306/db_test",
        embedding_base_url="http://embed.local/v1", embedding_model="BAAI/bge-m3",
        embedding_api_key="sk-test", knowledge_milvus_uri="./data/t.db",
    )
    assert settings.kb_chunk_max_chars == 600
    assert settings.kb_chunk_overlap_chars == 80
    assert settings.kb_top_k == 3
    assert settings.kb_min_score == 0.35
    with pytest.raises(ValidationError):
        Settings(..., kb_chunk_max_chars=50, kb_chunk_overlap_chars=80)
```

- [ ] **Step 4: 运行测试确认失败**

Run: `uv run pytest tests/test_config.py -q`
Expected: FAIL（`Settings` 没有 `kb_chunk_max_chars`，`ValidationError` 未触发）

- [ ] **Step 5: 加配置字段与校验**

`app/config.py` 在既有字段后追加上述 11 个字段（`embedding_api_key: SecretStr = Field(min_length=1)`），并在 `validate_token_budgets` 后加：

```python
@model_validator(mode="after")
def validate_kb_settings(self) -> "Settings":
    if self.kb_chunk_overlap_chars >= self.kb_chunk_max_chars:
        raise ValueError("KB_CHUNK_OVERLAP_CHARS must be smaller than KB_CHUNK_MAX_CHARS")
    if self.embedding_dimension <= 0:
        raise ValueError("EMBEDDING_DIMENSION must be positive")
    if self.kb_top_k < 1:
        raise ValueError("KB_TOP_K must be at least 1")
    return self
```

同步更新 `.env.example`（新增 spec 6.1 的 11 个键，`EMBEDDING_API_KEY` 用占位值）、`.gitignore`（追加 `data/*.db/`、`.uv-cache/`）。

- [ ] **Step 6: 写失败的 ORM 往返测试**

`tests/test_kb_models.py`：

```python
async def test_knowledge_chunk_roundtrip(test_sessionmaker, clean_db):
    async with test_sessionmaker() as session:
        first = KnowledgeChunk(category="退货退款政策", questions="适用范围",
                               answer="7 天内", section_path="退货退款政策 > 无理由退货 > 适用范围",
                               content_type="policy", is_key_clause=True)
        second = KnowledgeChunk(category="退货退款政策", questions="退款时效",
                                answer="原路退回", section_path="退货退款政策 > 无理由退货 > 退款时效",
                                content_type="policy", is_key_clause=False)
        session.add_all([first, second]); await session.flush()
        first.next_chunk_id = second.id; second.prev_chunk_id = first.id
        await session.commit()
        await session.refresh(first)
        assert first.vectorize_status == "pending"
        assert first.vector_id is None
        assert first.is_key_clause is True
        assert first.next_chunk_id == second.id

async def test_staging_enum_default(test_sessionmaker, clean_db):
    async with test_sessionmaker() as session:
        row = QAExtractionStaging(batch_no="20261120-001", source_ref="conversation:1",
                                  question="邮费多少", answer="满 99 包邮")
        session.add(row); await session.commit(); await session.refresh(row)
        assert row.status == "extracted"
```

- [ ] **Step 7: 运行测试确认失败，然后加模型**

Run: `uv run pytest tests/test_kb_models.py -q` → FAIL（`ImportError: cannot import name 'KnowledgeChunk'`）

在 `app/db/models.py` 追加两个映射：字段与 `sql/ch03ddl.sql` 逐字对齐；`vectorize_status`/`status` 用 `Enum(..., native_enum=True)`；`is_key_clause` 用 `Boolean`；`prev_chunk_id`/`next_chunk_id` 用 `ForeignKey("knowledge_chunks.id", ondelete="SET NULL")`。

- [ ] **Step 8: 让 `clean_db` 清理两张新表**

`tests/conftest.py` 的 `_clean_test_tables` 在删业务表**之前**加：

```python
await session.execute(update(KnowledgeChunk).values(prev_chunk_id=None, next_chunk_id=None))
await session.execute(delete(KnowledgeChunk))
await session.execute(delete(QAExtractionStaging))
```

- [ ] **Step 9: 全量测试并提交**

Run: `uv run pytest -q` → Expected: 全绿（既有 61 条 + 新增 3 条）
Commit: `feat: add chapter 3 settings, tables and ORM models`

---

### Task 2: Milvus Lite 客户端封装（真库自检）

**Files:**
- Create: `app/knowledge/__init__.py`（空）、`app/knowledge/models.py`（仅 `VectorHit`）、`app/knowledge/milvus_store.py`
- Create: `tests/test_milvus_store.py`

**Interfaces:**
- Consumes: `pymilvus.MilvusClient`。
- Produces:
  - `@dataclass(frozen=True) VectorHit: chunk_id: int; distance: float`
  - `class KnowledgeVectorStore(uri: str, dimension: int, collection: str = "knowledge")`
  - `.ensure_collection() -> None`、`.has_collection() -> bool`、`.upsert(rows: Sequence[tuple[int, str, list[float]]]) -> None`（元组是 `(chunk_id, content_type, vector)`，与集合的 `content_type VARCHAR(32)` 字段对齐）、`.search(vector: list[float], limit: int) -> list[VectorHit]`、`.count() -> int`、`.delete_ids(ids: Sequence[str]) -> None`、`.recreate() -> None`、`.close() -> None`
  - 全部同步方法：`pymilvus` 的 `MilvusClient` 是同步的，异步调用方用 `asyncio.to_thread` 包。

- [ ] **Step 1: 先跑 API 自检脚本**

```powershell
uv run python -c "
from pymilvus import MilvusClient, DataType
c = MilvusClient('./.uv-cache/milvus-probe')
s = c.create_schema(auto_id=False)
s.add_field('id', DataType.VARCHAR, max_length=64, is_primary=True, auto_id=False)
s.add_field('vector', DataType.FLOAT_VECTOR, dim=4)
s.add_field('chunk_id', DataType.INT64)
ip = c.prepare_index_params(); ip.add_index(field_name='vector', index_type='AUTOINDEX', metric_type='COSINE')
c.create_collection('knowledge', schema=s, index_params=ip)
c.upsert('knowledge', [{'id':'1','vector':[1,0,0,0],'chunk_id':1,'content_type':'faq'}])
c.upsert('knowledge', [{'id':'1','vector':[1,0,0,0],'chunk_id':1,'content_type':'faq'}])
print('count', c.query('knowledge', filter='chunk_id >= 0', output_fields=['count(*)']))
print(c.search('knowledge', data=[[1,0,0,0]], limit=3, output_fields=['chunk_id']))
"
```

Expected: 打印 `count` 为 1（同主键 upsert 去重）与命中列表含 `chunk_id`/`distance`。**若签名与 spec 4 的 Context7 结论不符，STOP 报 BLOCKED 并附实际报错——不得凭记忆改 API。**

- [ ] **Step 2: 写失败的测试**

```python
def test_upsert_same_pk_is_idempotent(tmp_path):
    store = KnowledgeVectorStore(str(tmp_path / "kb.db"), dimension=4)
    store.ensure_collection()
    rows = [(1, "faq", [1.0, 0.0, 0.0, 0.0])]
    store.upsert(rows); store.upsert(rows)
    assert store.count() == 1
    store.close()

def test_search_orders_by_cosine(tmp_path):
    store = KnowledgeVectorStore(str(tmp_path / "kb.db"), dimension=4)
    store.ensure_collection()
    store.upsert([(1, "faq", [1.0, 0.0, 0.0, 0.0]), (2, "policy", [0.0, 1.0, 0.0, 0.0])])
    hits = store.search([0.9, 0.1, 0.0, 0.0], limit=2)
    assert [h.chunk_id for h in hits] == [1, 2]
    assert hits[0].distance > hits[1].distance
    store.close()

def test_dimension_mismatch_raises(tmp_path):
    store = KnowledgeVectorStore(str(tmp_path / "kb.db"), dimension=4)
    store.ensure_collection()
    with pytest.raises(MilvusException):
        store.upsert([(1, "faq", [1.0, 0.0])])
    store.close()

def test_second_process_gets_readable_lock_error(tmp_path):
    first = KnowledgeVectorStore(str(tmp_path / "kb.db"), dimension=4)
    first.ensure_collection()
    second = KnowledgeVectorStore(str(tmp_path / "kb.db"), dimension=4)
    with pytest.raises(MilvusLiteLockedError):
        second.ensure_collection()
    first.close(); second.close()
```

- [ ] **Step 3: 运行确认失败**

Run: `uv run pytest tests/test_milvus_store.py -q`
Expected: FAIL（`ModuleNotFoundError: app.knowledge`）

- [ ] **Step 4: 实现 `KnowledgeVectorStore`**

要点：`ensure_collection` 已存在则直接返回并校验维度（`describe_collection` 里 `dim` 不符抛 `MilvusSchemaMismatchError`）；`search` 用 `search_params={"metric_type": "COSINE"}`、`output_fields=["chunk_id"]`；`count` 用 `query(filter="chunk_id >= 0", output_fields=["count(*)"])` 取实时行数；锁冲突异常包成自定义 `MilvusLiteLockedError`（消息含「另一个进程正在使用同一个 Milvus Lite 库」）。

- [ ] **Step 5: 测试通过并提交**

Run: `uv run pytest tests/test_milvus_store.py -q` → PASS
Commit: `feat: add milvus lite vector store wrapper`

---

### Task 3: BGE-M3 嵌入客户端

**Files:**
- Create: `app/knowledge/embedder.py`、`tests/test_embedder.py`

**Interfaces:**
- Consumes: `httpx.AsyncClient`、`Settings`。
- Produces:
  - `class EmbeddingClient(base_url, api_key, model, dimension, batch_size=16, timeout=30.0, max_attempts=3)`
  - `async def embed(self, texts: Sequence[str]) -> list[list[float]]`
  - `async def aclose(self) -> None`
  - `class EmbeddingError(Exception)`
  - `def build_embedding_client(settings: Settings) -> EmbeddingClient`

- [ ] **Step 1: 写失败的测试（用 MockTransport，不打真实网络）**

```python
async def test_embed_batches_and_preserves_order():
    calls = []
    def handler(request):
        body = json.loads(request.content)
        calls.append(body["input"])
        return httpx.Response(200, json={"data": [
            {"embedding": [float(len(t))] * 4, "index": i} for i, t in enumerate(body["input"])
        ]})
    client = EmbeddingClient(base_url="http://e.local/v1", api_key="k", model="BAAI/bge-m3",
                             dimension=4, batch_size=2,
                             transport=httpx.MockTransport(handler))
    vectors = await client.embed(["a", "bb", "ccc"])
    assert [len(c) for c in calls] == [2, 1]
    assert vectors == [[1.0]*4, [2.0]*4, [3.0]*4]

async def test_embed_retries_then_succeeds():
    state = {"n": 0}
    def handler(request):
        state["n"] += 1
        if state["n"] < 3:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json={"data": [{"embedding": [0.0]*4, "index": 0}]})
    client = EmbeddingClient(..., batch_size=8, transport=httpx.MockTransport(handler))
    assert await client.embed(["x"]) == [[0.0]*4]
    assert state["n"] == 3

async def test_embed_dimension_mismatch_raises():
    def handler(request):
        return httpx.Response(200, json={"data": [{"embedding": [0.0]*3, "index": 0}]})
    client = EmbeddingClient(..., dimension=4, transport=httpx.MockTransport(handler))
    with pytest.raises(EmbeddingError): await client.embed(["x"])

async def test_embed_empty_short_circuits():
    calls = []
    client = EmbeddingClient(..., transport=httpx.MockTransport(lambda r: calls.append(r)))
    assert await client.embed([]) == []
    assert calls == []
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_embedder.py -q` → FAIL（模块不存在）

- [ ] **Step 3: 实现客户端**

`POST {base_url}/embeddings`，头 `Authorization: Bearer <key>`，body `{"model", "input": [...], "encoding_format": "float"}`；按 `batch_size` 切片顺序请求；`5xx`/超时重试 `max_attempts` 次，指数退避 `0.5 * 2**n` 秒；`4xx` 立即 `EmbeddingError`；返回条数与维度不符抛 `EmbeddingError`；`transport` 参数仅供测试注入。日志只打批大小与错误码，**不打密钥、不打文本内容**。

- [ ] **Step 4: 真实接口冒烟（一次，验证 key 与网络）**

```powershell
uv run python -c "
import asyncio
from app.config import get_settings
from app.knowledge.embedder import build_embedding_client
async def main():
    s = get_settings(); c = build_embedding_client(s)
    v = await c.embed(['邮费是多少', '退货运费怎么算'])
    await c.aclose()
    print(len(v), len(v[0]), round(sum(x*x for x in v[0])**0.5, 4))
asyncio.run(main())"
```

Expected: 打印 `2 1024 1.0`（或非常接近 1）。失败则把错误码贴出来并 STOP。

- [ ] **Step 5: 提交**

Run: `uv run pytest tests/test_embedder.py -q` → PASS
Commit: `feat: add bge-m3 embedding client`

---

### Task 4: Markdown 结构感知切分器

**Files:**
- Modify: `app/knowledge/models.py`（加 `SectionChunk`）
- Create: `app/knowledge/chunker.py`、`tests/test_chunker.py`

**Interfaces:**
- Consumes: 无。
- Produces:
  - `@dataclass(frozen=True) SectionChunk: heading_path: tuple[str, ...]; text: str; is_table: bool = False; table_header: str | None = None`
  - `def split_markdown(text: str, *, max_chars: int, overlap_chars: int, table_rows_per_chunk: int) -> list[SectionChunk]`

- [ ] **Step 1: 写失败的测试**

```python
DOC = """# 售后手册

## 常见问题处理时限

| 问题类型 | 首次响应 | 处理时限 |
| --- | --- | --- |
| 退款 | 2 小时 | 3 个工作日 |
| 换货 | 2 小时 | 5 个工作日 |
| 维修 | 4 小时 | 7 个工作日 |

## 保修说明

电子类商品保修 12 个月,自签收日起算。
"""

def test_headings_become_sections_with_paths():
    chunks = split_markdown(DOC, max_chars=600, overlap_chars=80, table_rows_per_chunk=10)
    assert [c.heading_path for c in chunks] == [
        ("售后手册", "常见问题处理时限"), ("售后手册", "保修说明")]

def test_big_table_repeats_header_in_every_chunk():
    chunks = split_markdown(DOC, max_chars=600, overlap_chars=80, table_rows_per_chunk=2)
    tables = [c for c in chunks if c.is_table]
    assert len(tables) == 2
    for c in tables:
        assert c.table_header is not None
        assert "问题类型" in c.text and "---" in c.text
    assert "退款" in tables[0].text and "维修" in tables[1].text
    assert "维修" not in tables[0].text

def test_long_section_splits_with_sentence_overlap():
    text = "# 政策\n\n" + "。".join(["第一句话说清楚状况"] * 40) + "。"
    chunks = split_markdown(text, max_chars=120, overlap_chars=40, table_rows_per_chunk=6)
    assert len(chunks) > 1
    assert all(len(c.text) <= 120 for c in chunks)
    assert all(c.text.endswith("。") for c in chunks)
    assert chunks[0].text[-40:] .endswith("。")

def test_unpunctuated_long_block_hard_splits():
    chunks = split_markdown("# 长文\n\n" + "啊" * 500, max_chars=100, overlap_chars=20, table_rows_per_chunk=6)
    assert "".join(c.text for c in chunks) .count("啊") >= 500

def test_heading_without_body_produces_no_chunk():
    chunks = split_markdown("# A\n\n## B\n\n正文\n", max_chars=600, overlap_chars=80, table_rows_per_chunk=6)
    assert len(chunks) == 1 and chunks[0].heading_path == ("A", "B")

def test_table_without_separator_falls_back_to_paragraph():
    chunks = split_markdown("# T\n\n| a | b |\n| 1 | 2 |\n", max_chars=600, overlap_chars=80, table_rows_per_chunk=1)
    assert all(not c.is_table for c in chunks)
    assert "| a | b |" in chunks[0].text
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_chunker.py -q` → FAIL（模块不存在）

- [ ] **Step 3: 实现切分器**

按 spec 7.1 的八步：块分类（标题/段落/列表/表格/代码块整体）→ 标题栈建路径 → 叶子归组 → 超限递归切（块级贪心 → 句级贪心 → 硬切并 `logger.warning`）→ 重叠从上一块尾部向前推到句子起点（找不到句界就不加）→ 表格按行切并复刻表头两行、正文以 `表：<标题>` 起头、不加重叠 → 空节不产块。表格判定要求第二行匹配 `^\|[\s:\-|]+\|$`，否则降级为段落。

- [ ] **Step 4: 测试通过并提交**

Run: `uv run pytest tests/test_chunker.py -q` → PASS
Commit: `feat: add structure-aware markdown chunker`

---

### Task 5: 装载器（文档 / faq 表 → 知识记录）

**Files:**
- Modify: `app/knowledge/models.py`（加 `KnowledgeRecord`）
- Create: `app/knowledge/loader.py`、`tests/test_loader.py`

**Interfaces:**
- Consumes: `split_markdown`；`app.db.models.FAQ`。
- Produces:
  - `@dataclass KnowledgeRecord: category: str; questions: str; answer: str; section_path: str; content_type: str; is_key_clause: bool; source_root: str`
  - `FAQ_SKIP_RULES: dict[str, str]`
  - `def build_embedding_text(record: KnowledgeRecord) -> str`
  - `def load_document(path: Path, *, settings: Settings) -> list[KnowledgeRecord]`
  - `def load_documents(docs_dir: Path, *, settings: Settings) -> tuple[list[KnowledgeRecord], list[str]]`
  - `def load_faq_records(rows: Iterable[FAQ]) -> tuple[list[KnowledgeRecord], list[str]]`

- [ ] **Step 1: 写失败的测试**

```python
def test_section_fields_and_embedding_text(tmp_path):
    doc = tmp_path / "returns-policy.md"
    doc.write_text("# 退货退款政策\n\n## 无理由退货\n\n### 适用范围\n\n自签收之日起 7 天内可退。\n", encoding="utf-8")
    records = load_document(doc, settings=make_settings())
    assert len(records) == 1
    r = records[0]
    assert r.category == "退货退款政策 > 无理由退货"
    assert r.questions == "适用范围"
    assert r.section_path == "退货退款政策 > 无理由退货 > 适用范围"
    assert r.content_type == "policy"
    assert r.source_root == "退货退款政策"
    assert r.is_key_clause is True           # 命中「退货」
    assert build_embedding_text(r) == "退货退款政策 > 无理由退货\n适用范围\n自签收之日起 7 天内可退。"

def test_single_h1_falls_back_to_h1_as_category(tmp_path):
    doc = tmp_path / "x.md"; doc.write_text("# 只有标题\n\n正文。\n", encoding="utf-8")
    r = load_document(doc, settings=make_settings())[0]
    assert r.category == "只有标题"

def test_sibling_chunks_get_unique_section_path(tmp_path):
    rows = "\n".join(f"| r{i} | {i} |" for i in range(6))
    doc = tmp_path / "after-sales-manual.md"
    doc.write_text(f"# 售后手册\n\n## 时限\n\n| 类型 | 时限 |\n| --- | --- |\n{rows}\n", encoding="utf-8")
    records = load_document(doc, settings=make_settings(kb_table_rows_per_chunk=2))
    assert [r.section_path for r in records] == ["售后手册 > 时限", "售后手册 > 时限 #2", "售后手册 > 时限 #3"]

def test_faq_skip_rules_keep_three_rows():
    rows = [FAQ(id=1, question="退货政策是什么？", answer="A", category="售后"),
            FAQ(id=7, question="运费怎么算？", answer="B", category="物流")]
    records, skipped = load_faq_records(rows)
    assert [r.questions for r in records] == ["退货政策是什么？"]
    assert records[0].section_path == "FAQ 表 > 售后"
    assert len(skipped) == 1 and "运费怎么算？" in skipped[0]

def test_empty_docs_dir_raises(tmp_path):
    with pytest.raises(EmptyKnowledgeBaseError):
        load_documents(tmp_path, settings=make_settings())
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_loader.py -q` → FAIL

- [ ] **Step 3: 实现装载器**

`content_type` 按 spec 7.2 的六条文件名映射，未知落 `manual`；`is_key_clause` 命中关键词表（spec 7.2）即真；兄弟块 `section_path` 追加 ` #i`（i≥2）；`FAQ_SKIP_RULES` 写死 spec 里那 4 条问法与原因；`source_root` = 文档 h1 标题 / `"FAQ 表"`；空目录或零记录抛 `EmptyKnowledgeBaseError`。

- [ ] **Step 4: 测试通过并提交**

Run: `uv run pytest tests/test_loader.py -q` → PASS
Commit: `feat: add knowledge loader with faq conflict filtering`

---

### Task 6: MySQL 仓储（自然键、指针、按状态取批、暂存表）

**Files:**
- Create: `app/knowledge/repository.py`、`tests/test_knowledge_repository.py`

**Interfaces:**
- Consumes: `KnowledgeChunk`、`QAExtractionStaging`、`KnowledgeRecord`。
- Produces:
  - `class KnowledgeChunkRepository(session: AsyncSession)`
    - `async def upsert_many(self, records: Sequence[KnowledgeRecord]) -> tuple[list[KnowledgeChunk], int]`（返回本轮记录与新建数；同组内按顺序回填前后指针）
    - `async def pending(self, limit: int) -> list[KnowledgeChunk]`
    - `async def by_ids(self, ids: Sequence[int]) -> list[KnowledgeChunk]`
    - `async def mark_done(self, chunk_id: int, vector_id: str) -> None`
    - `async def prune(self, source_root: str, keep_keys: set[tuple[str, str, str]]) -> list[KnowledgeChunk]`
    - `async def reset_all_pending(self) -> int`
    - `async def counts(self) -> dict[str, int]`（`pending` / `done` / `total`）
  - `class QAStagingRepository(session: AsyncSession)`
    - `async def add_batch(self, batch_no: str, items: Sequence[tuple[str, str, str]]) -> int`
    - `async def extracted(self) -> list[QAExtractionStaging]`
    - `async def mark(self, ids: Sequence[int], status: str) -> None`
    - `async def question_keys(self) -> set[str]`

- [ ] **Step 1: 写失败的测试**

```python
async def test_upsert_is_idempotent_and_resets_pending(test_sessionmaker, clean_db):
    rec = make_record(questions="运费怎么算", answer="满 99 包邮")
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        created, new_count = await repo.upsert_many([rec]); await session.commit()
        assert new_count == 1
        await repo.mark_done(created[0].id, "1"); await session.commit()

        updated, again = await repo.upsert_many([replace(rec, answer="满 99 包邮,未满 10 元")])
        await session.commit()
        assert again == 0
        assert updated[0].id == created[0].id
        assert updated[0].vectorize_status == "pending"
        assert updated[0].answer.endswith("未满 10 元")

async def test_pointers_are_linked_within_batch(test_sessionmaker, clean_db):
    records = [make_record(questions="a", answer="1"), make_record(questions="b", answer="2")]
    async with test_sessionmaker() as session:
        rows, _ = await KnowledgeChunkRepository(session).upsert_many(records); await session.commit()
        assert rows[0].next_chunk_id == rows[1].id and rows[1].prev_chunk_id == rows[0].id

async def test_prune_removes_rows_not_in_keep_set(test_sessionmaker, clean_db):
    async with test_sessionmaker() as session:
        repo = KnowledgeChunkRepository(session)
        rows, _ = await repo.upsert_many([make_record(questions="a"), make_record(questions="b")])
        await session.commit()
        deleted = await repo.prune("退货退款政策", {key_of(rows[0])}); await session.commit()
        assert [r.id for r in deleted] == [rows[1].id]
        assert [r.id for r in await repo.by_ids([rows[0].id, rows[1].id])] == [rows[0].id]

async def test_counts_and_reset_all_pending(test_sessionmaker, clean_db):
    ...  # 两行、一行 done、reset 后 pending=2 total=2

async def test_staging_dedupes_on_batch_and_question(test_sessionmaker, clean_db):
    async with test_sessionmaker() as session:
        repo = QAStagingRepository(session)
        assert await repo.add_batch("b1", [("conversation:1", "邮费多少", "满 99 包邮")]) == 1
        assert await repo.add_batch("b1", [("conversation:1", "邮费多少", "满 99 包邮")]) == 0
```

- [ ] **Step 2: 运行确认失败** — `uv run pytest tests/test_knowledge_repository.py -q` → FAIL

- [ ] **Step 3: 实现仓储**

`upsert_many` 按自然键 `(content_type, section_path, questions)` `select` 命中则更新 `answer`/`category`/`is_key_clause` 且强制 `vectorize_status="pending"`、`vector_id=None`；未命中则插入；`flush` 后按顺序设 `prev/next`，并提交。`prune` 用 `section_path LIKE f"{source_root}%"` 圈定来源，删除不在 `keep_keys` 里的行，返回被删行（调用方拿 id 去删 Milvus）。`QAStagingRepository.add_batch` 逐条按 `(batch_no, question)` 查重。

- [ ] **Step 4: 测试通过并提交**

Run: `uv run pytest tests/test_knowledge_repository.py -q` → PASS
Commit: `feat: add knowledge and staging repositories`

---

### Task 7: 双写编排、断点续跑、按来源清理

**Files:**
- Create: `app/knowledge/ingest.py`、`tests/test_ingest.py`

**Interfaces:**
- Consumes: `KnowledgeChunkRepository`、`KnowledgeVectorStore`、`EmbeddingClient`、`KnowledgeRecord`。
- Produces:
  - `@dataclass IngestReport: created: int; updated: int; embedded: int; pruned: int; pending_left: int`
  - `async def ingest_records(records, *, session_factory, embedder, store, prune: bool = True, batch_size: int = 16, crash_after: int | None = None) -> IngestReport`
  - `async def embed_pending(*, session_factory, embedder, store, batch_size: int = 16, crash_after: int | None = None) -> int`

- [ ] **Step 1: 写失败的测试（真 Milvus Lite + 假 embedder）**

```python
async def test_records_go_pending_then_done(tmp_path, test_sessionmaker, clean_db):
    store = KnowledgeVectorStore(str(tmp_path / "kb.db"), 4); store.ensure_collection()
    report = await ingest_records([rec], session_factory=test_sessionmaker, embedder=FakeEmbedder(4),
                                  store=store, batch_size=2)
    assert (report.created, report.embedded, report.pending_left) == (1, 1, 0)
    async with test_sessionmaker() as s:
        row = (await KnowledgeChunkRepository(s).pending(10))
        assert row == []
        assert (await KnowledgeChunkRepository(s).counts()) == {"pending": 0, "done": 1, "total": 1}
    assert store.count() == 1

async def test_crash_leaves_pending_and_rerun_fills_gap(tmp_path, test_sessionmaker, clean_db):
    records = [make_record(questions=f"q{i}") for i in range(5)]
    store = KnowledgeVectorStore(str(tmp_path / "kb.db"), 4); store.ensure_collection()
    with pytest.raises(InjectedCrash):
        await ingest_records(records, session_factory=..., embedder=FakeEmbedder(4), store=store,
                             batch_size=2, crash_after=1)
    async with test_sessionmaker() as s:
        assert (await KnowledgeChunkRepository(s).counts())["pending"] == 3
    await embed_pending(session_factory=..., embedder=FakeEmbedder(4), store=store, batch_size=2)
    async with test_sessionmaker() as s:
        assert (await KnowledgeChunkRepository(s).counts())["pending"] == 0
        assert all(r.vector_id for r in await KnowledgeChunkRepository(s).by_ids([1,2,3,4,5]))
    assert store.count() == 5

async def test_prune_deletes_stale_rows_and_vectors(tmp_path, ...):
    ...  # 先建 2 条,再用只含第 1 条 records 重跑,断言第 2 条行与向量都没了

async def test_embed_pending_skips_done_rows(tmp_path, ...):
    ...  # 断言 FakeEmbedder 只被调用一次且文本数 == pending 条数
```

- [ ] **Step 2: 运行确认失败** — `uv run pytest tests/test_ingest.py -q` → FAIL

- [ ] **Step 3: 实现编排**

`ingest_records`：① 按 `source_root` 分组调 `upsert_many`；② `prune` 时算本次自然键集合并删多余行，删掉的 `id` 同步 `store.delete_ids([str(i)])`；③ 调 `embed_pending`。`embed_pending`：循环 `repo.pending(batch_size)` → `embedder.embed([build_embedding_text(...)])` → `store.upsert([(id, chunk.content_type, vec)])` → `repo.mark_done(id, str(id))`，每批一个事务；`crash_after` 批数用完后抛 `InjectedCrash`（测试与演示专用）。

- [ ] **Step 4: 测试通过并提交**

Run: `uv run pytest tests/test_ingest.py -q` → PASS
Commit: `feat: add dual-write ingest with resumable pending state`

---

### Task 8: 历史对话挖知识

**Files:**
- Create: `app/knowledge/mining.py`、`app/knowledge/prompts.py`、`tests/test_mining.py`

**Interfaces:**
- Consumes: `build_chat_model`、`QAStagingRepository`、`EmbeddingClient`、`ingest_records`。
- Produces:
  - `MINING_PROMPT_TEMPLATE: str`
  - `@dataclass MinedPair: question: str; answer: str`
  - `def render_mining_prompt(transcript: str) -> str`
  - `def parse_pairs(raw: str) -> list[MinedPair]`（剥 ```json 围栏、校验字段）
  - `async def extract_pairs(transcript: str, *, llm) -> list[MinedPair]`
  - `@dataclass MiningReport: batches: int; extracted: int; kept: int; discarded: int`
  - `async def mine(*, session_factory, llm, embedder, store, batch_size: int = 5, dedupe_threshold: float = 0.92, max_conversations: int | None = None) -> MiningReport`

- [ ] **Step 1: 写失败的测试**

```python
async def test_extract_pairs_parses_fenced_json():
    llm = FakeJsonModel('```json\n[{"question":"邮费多少","answer":"满 99 包邮"}]\n```')
    assert await extract_pairs("...", llm=llm) == [MinedPair("邮费多少", "满 99 包邮")]

async def test_invalid_json_retries_once_then_skips():
    llm = FakeJsonModel(["not json", "still bad"])
    assert await extract_pairs("...", llm=llm) == []
    assert llm.calls == 2

async def test_mine_fills_staging_and_dedupes(test_sessionmaker, clean_db, tmp_path):
    ...  # 两条会话 → 抽 3 对(其中 1 对重复) → staging 3 行,1 行 discarded,kept 2 进 knowledge_chunks

async def test_semantic_duplicate_marked_discarded(test_sessionmaker, clean_db, tmp_path):
    ...  # FakeEmbedder 返回固定向量使两对 cosine >= 0.92
```

- [ ] **Step 2: 运行确认失败** — `uv run pytest tests/test_mining.py -q` → FAIL

- [ ] **Step 3: 实现挖掘**

只取完整轮次（user + 其后 assistant 且无 `tool_calls` 且 content 非空）；`batch_size` 个会话拼成一段 transcript（`用户:`/`客服:`）；prompt 明确「只抽对话里明确问过且明确答过的问答对、不改写不补充、answer 必须能在对话中找到依据、只输出 JSON 数组」；`temperature=0`；解析失败重试 1 次，仍失败则跳过整批并 `logger.warning`。全部批次落 staging（`status='extracted'`）后统一去重：问法归一化（去空白/标点/小写）精确重复 → `discarded`；与 kept 集合 + `knowledge_chunks` 已有 questions 的余弦 `>= dedupe_threshold` → `discarded`；kept 转 `KnowledgeRecord(content_type="mined", category="历史对话挖掘", section_path="历史对话挖掘", source_root="历史对话挖掘")` 后走 `ingest_records`。

- [ ] **Step 4: 测试通过并提交**

Run: `uv run pytest tests/test_mining.py -q` → PASS
Commit: `feat: add chat mining pipeline with staging and dedupe`

---

### Task 9: `query_faq` 换成向量检索（契约不变）

**Files:**
- Create: `app/knowledge/retrieval.py`、`app/knowledge/service.py`、`tests/test_retrieval.py`
- Modify: `app/tools/business.py`、`app/prompts.py`、`tests/test_business_tools.py`、`tests/test_tool_registry.py`、`evals/tool_cases.jsonl`、`evals/run_tool_eval.py`

**Interfaces:**
- Consumes: `KnowledgeVectorStore`、`EmbeddingClient`、`KnowledgeChunkRepository`。
- Produces:
  - `@dataclass(frozen=True) RetrievedChunk: chunk_id: int; score: float; category: str; question: str; answer: str; section_path: str`
  - `class KnowledgeRetriever(session_factory, embedder, store, top_k: int, min_score: float)`
    - `async def search(self, query: str, limit: int | None = None) -> list[RetrievedChunk]`
  - `class KnowledgeService: retriever; embedder; store; async def aclose(self)`
  - `def build_knowledge_service(settings) -> KnowledgeService`、`@lru_cache get_knowledge_service(settings)`、`reset_knowledge_service() -> None`
  - `build_faq_tool(session_factory, settings: Settings | None = None, knowledge_service: KnowledgeService | None = None)`

- [ ] **Step 1: 写失败的检索测试**

```python
async def test_search_hydrates_from_mysql_and_filters_low_scores(tmp_path, test_sessionmaker, clean_db):
    ...  # 两行 done,假 store 返回 [(1, 0.9), (2, 0.1)],min_score=0.35 → 只返回 chunk 1
    assert [c.chunk_id for c in hits] == [1]
    assert hits[0].question == "运费怎么算"
    assert hits[0].answer.startswith("单笔订单满 99")

async def test_missing_mysql_row_is_skipped(tmp_path, ...):
    ...  # store 返回 chunk_id=999,库里没有 → 返回 [] 且不抛

async def test_empty_collection_returns_empty(tmp_path, ...):
    ...  # 集合不存在/为空 → stats: total=0、found=false
```

- [ ] **Step 2: 运行确认失败** — `uv run pytest tests/test_retrieval.py -q` → FAIL

- [ ] **Step 3: 实现检索与服务**

`search`：`strip` 空 → `[]`；`embedder.embed([query])`；`asyncio.to_thread(store.search, vector, limit or top_k)`；按 `distance >= min_score` 过滤；`repo.by_ids` 批量取原文；MySQL 缺失跳过并 `logger.warning`；`question` 取 `questions.replace("\n", " / ")`。

`service.py`：`build_knowledge_service` 用 settings 构造三个依赖；`get_knowledge_service` 用 `lru_cache`；`reset_knowledge_service()` 清缓存并 `await` 关闭（`close` 用 `asyncio.to_thread(store.close)`）。

- [ ] **Step 4: 让 `query_faq` 用上检索，签名不变**

`app/tools/business.py`：

```python
def build_faq_tool(session_factory, settings=None, knowledge_service=None):
    @tool(args_schema=QueryFAQInput)
    async def query_faq(query: str, limit: int = 3) -> dict:
        """用语义检索查询常见问题,返回命中的问题、答案和分类。直接用用户原话描述的问题查询即可,查不到时 found 为 false。"""
        ...
```

内部：空 query 短路；`service = knowledge_service or get_knowledge_service(settings or get_settings())`；`hits = await service.retriever.search(query, limit)`；返回 `{"found": bool(hits), "matches": [{"question": h.question, "answer": h.answer, "category": h.category}]}`。`build_business_tools` 与 `build_default_registry` 签名不变。

- [ ] **Step 5: 改测试与提示词**

`tests/test_business_tools.py`：既有 `test_faq_tool_*` 改成注入 `FakeKnowledgeService`，断言空 query、阈值过滤后的 `found`、返回结构三键齐全。
`app/prompts.py`：把「query_faq 使用用户原话中的关键词，不要自行替换同义词」改为「query_faq 直接用用户原话描述的问题查询即可，无需自行改写」。
`evals/tool_cases.jsonl`：`faq_shipping_fee_miss` 改名为 `faq_shipping_fee_hit`，`expected_tool` 仍 `query_faq`；`evals/run_tool_eval.py` 的 `faq_miss_held` 改成 `faq_hit_held`：`selected == "query_faq"` 时执行工具并要求 `found is True` 且 `matches` 中任一条 `answer` 含「运费」。

- [ ] **Step 6: 全量测试并提交**

Run: `uv run pytest -q` → PASS
Commit: `feat: switch query_faq to vector retrieval`

---

### Task 10: 建库/挖掘命令与评估集

**Files:**
- Create: `scripts/build_knowledge.py`、`scripts/mine_chat_knowledge.py`
- Create: `evals/kb_cases.jsonl`、`evals/run_kb_eval.py`、`evals/mining_cases.jsonl`、`evals/run_mining_eval.py`

**Interfaces:**
- Consumes: Task 5–9 的全部接口。
- Produces: 四个可执行入口；`build_knowledge` 支持 `--docs`、`--only-pending`、`--recreate-collection`、`--no-prune`、`--simulate-crash-after N`；`mine_chat_knowledge` 支持 `--batch-size`、`--max-conversations`、`--dedupe-threshold`。

- [ ] **Step 1: 写建库命令**

`scripts/build_knowledge.py`：`sys.path.insert(0, parents[1])` 后 argparse；流程 = `load_documents` + `load_faq_records`（从 MySQL 读 `faq`）→ `ingest_records`；`--only-pending` 只调 `embed_pending`；`--recreate-collection` 先 `store.recreate()` 再 `repo.reset_all_pending()`；末行打印 `created/updated/embedded/pruned/pending_left` 与跳过的 FAQ 行；失败非零退出。

- [ ] **Step 2: 写挖掘命令**

`scripts/mine_chat_knowledge.py`：读 settings → `build_chat_model(settings, temperature=0)` → `mine(...)` → 打印 `batches/extracted/kept/discarded`；`finally` 里 `await dispose_engine()` 与关闭 store/embedder（避免 aiomysql 收尾告警）。

- [ ] **Step 3: 写召回评估集与运行器**

`evals/kb_cases.jsonl` 写 spec 12.2 的 8 条正例 + 3 条负例，字段 `{"id","query","expect_section","expect_any","expect_found"}`。

`evals/run_kb_eval.py` 要点：

```python
hit = lambda c, case: (case["expect_section"].lower() in c.section_path.lower()) or any(k in c.answer for k in case["expect_any"])
```

逐条打印 `id / top1 section_path / score / 判定`；门禁 `Top-1 >= 0.75 and Top-3 >= 0.90 and 负例全部 found=false`；再扫 `[0.20,0.25,0.30,0.35,0.40,0.45]` 打印每档正例命中与负例通过数，最后打印建议阈值。退出码 0/1。

- [ ] **Step 4: 写挖掘评估集与运行器**

`evals/mining_cases.jsonl` 4 条（明确问答、多轮追问、只问没答、闲聊），字段 `{"id","transcript","must_extract","must_not_extract"}`。`run_mining_eval.py` 用真实 LLM 跑 `extract_pairs`，按 spec 12.3 三条门禁判定，逐条打印抽出的问答对。

- [ ] **Step 5: 真跑建库 + 召回评估（定阈值）**

```powershell
uv run python scripts/build_knowledge.py --docs data/kb
uv run python -m evals.run_kb_eval
```

Expected: 建库打印块数与 `pending_left=0`；评估打印每条命中与阈值扫描，门禁 PASS，记录实际阈值。

- [ ] **Step 6: 提交**

Commit: `feat: add knowledge build and mining commands with evals`

---

### Task 11: 验收演示、README 与 dev-notes

**Files:**
- Modify: `README.md`
- Modify: `dev-notes/ch03.md`
- Create: `demo/kb-queries.json`（验收用的两条 payload）

**Interfaces:** 只消费命令，不新增接口。

- [ ] **Step 1: 验收 1——换说法召回**

```powershell
uv run python -c "
import asyncio, json
from app.config import get_settings
from app.knowledge.service import build_knowledge_service
async def main():
    s = get_settings(); svc = build_knowledge_service(s)
    for c in await svc.retriever.search('邮费是多少', 3):
        print(round(c.score,4), c.section_path, '|', c.answer[:40])
    await svc.aclose()
asyncio.run(main())"
```

Expected: Top-1 `section_path` 含 `运费怎么算`。再把同样问题打到 `/api/chat/stream`，回答里给出「满 99 包邮 / 未满 10 元」。两条输出都贴进 dev-notes。

- [ ] **Step 2: 验收 2——中断后重跑补齐**

```powershell
uv run python scripts/build_knowledge.py --docs data/kb --recreate-collection
uv run python scripts/build_knowledge.py --docs data/kb --simulate-crash-after 2; echo "exit=$LASTEXITCODE"
uv run python -c "
import asyncio
from app.db.engine import get_sessionmaker
from app.knowledge.repository import KnowledgeChunkRepository
async def main():
    async with get_sessionmaker()() as s:
        print(await KnowledgeChunkRepository(s).counts())
asyncio.run(main())"
uv run python scripts/build_knowledge.py --only-pending
uv run python -c "...再打印 counts 与 vector_id IS NULL 计数、Milvus count..."
```

Expected: 中断后 `pending>0`；`--only-pending` 后 `pending=0`、`vector_id IS NULL` 为 0、Milvus 行数 == `done` 数。把三组数字贴进 dev-notes。

- [ ] **Step 3: README 第三章说明**

加：本章定位、新配置项、建表命令、建库/挖掘命令、定时任务示例（schtasks + cron）、评估命令、`KNOWLEDGE_MILVUS_URI` 是目录、且不能叫 `MILVUS_URI` 的说明、运费 10/6 元冲突是有意保留的文档矛盾、镜像安装提示；把「已知限制」里「FAQ 检索走 MySQL LIKE」一条替换为「dense 单路、无关键词/混合/重排」。

- [ ] **Step 4: dev-notes 追记**

按四标题补：Task 10 完成、Task 11 验收（含真实数字与阈值）、README 更新。

- [ ] **Step 5: 提交**

Run: `uv run pytest -q` → PASS
Commit: `docs: add chapter 3 acceptance notes and readme`

---

### Task 12: 最终评审与收尾

**Files:** 无新增；按评审结论修。

- [ ] **Step 1: 跑全部门禁**

```powershell
uv run pytest -q
uv run python -m evals.run_kb_eval
uv run python -m evals.run_mining_eval
uv run python -m evals.run_tool_eval
```

Expected: 全绿；三个评估 gate PASS；把每个命令的实际输出摘要记入 dev-notes。

- [ ] **Step 2: 全分支代码 review**

用 `code-review` 技能对 `ch03-vector-retrieval` 相对 `9ef7d11` 的 diff 做 Standards + Spec 两轴评审；结论（含 Critical/Important/Minor）写进 dev-notes 的「code review 结论」阶段。

- [ ] **Step 3: 应用评审修正并复跑**

每条修正单独提交；复跑 Step 1 的全部命令。

- [ ] **Step 4: finish**

用 `finishing-a-development-branch` 技能收尾；dev-notes 补「finish」阶段。交付物：功能演示命令、测试与评估结果、`dev-notes/ch03.md` 路径。

---

## Self-review checklist

- [x] 每条 spec 需求都能指到任务：切分 §7→T4；组装 §7.2→T5；双写/断点 §8→T6/T7；Milvus schema §8.3→T2；检索与契约 §9→T9；挖掘 §10→T8；命令 §11→T10；测试/评估 §12→T4–T10；验收 §12.4→T11；README/dev-notes §16→T11。
- [x] 类型一致：`KnowledgeRecord` 在 T5 定义、T6/T7/T8 消费；`VectorHit` T2 定义、T7/T9 消费；`RetrievedChunk` T9 定义并被 T9/T11 消费；`counts()` 返回 `{"pending","done","total"}` 三键在 T6/T7/T11 一致。
- [x] Review Focus 六条各自有测试：空库→T9；只有 h1→T5；表格缺分隔行→T4；无标点超长→T4；维度不符→T3；双进程锁→T2。
- [x] 没有「TBD」「处理边界情况」这类空步骤；每个代码步骤都给了签名与固定值。
