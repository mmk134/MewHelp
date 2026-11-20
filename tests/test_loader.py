"""Tests for assembling knowledge records from Markdown docs and FAQ rows."""

import pytest

from app.config import Settings
from app.db.models import FAQ
from app.knowledge.loader import (
    FAQ_SKIP_RULES,
    EmptyKnowledgeBaseError,
    build_embedding_text,
    load_document,
    load_documents,
    load_faq_records,
)


def make_settings(**overrides) -> Settings:
    base = Settings(
        _env_file=None,
        llm_base_url="http://test.local/v1",
        llm_model="test-model",
        llm_api_key="test-key",
        database_url="mysql+aiomysql://root:test@127.0.0.1:3306/mewhelp_test",
        embedding_base_url="http://embed.local/v1",
        embedding_model="BAAI/bge-m3",
        embedding_api_key="sk-test",
        knowledge_milvus_uri="./data/test.db",
    )
    return base.model_copy(update=overrides)


def write_doc(tmp_path, name: str, body: str):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def natural_keys(records) -> list[tuple[str, str, str]]:
    """The storage natural key T6/T7 upsert on."""
    return [(r.content_type, r.section_path, r.questions) for r in records]


def test_section_fields_and_embedding_text(tmp_path):
    doc = tmp_path / "returns-policy.md"
    # 注: brief 原 fixture 的 answer 是「自签收之日起 7 天内可退。」, 不含关键词表
    # 里的「退货」, 与「answer 含关键词 → is_key_clause」字段规则矛盾; 这里改成
    # sql/seed_ch02.sql 里 FAQ#1 答案中的「可申请退货」, 让该断言同时验证 keyword
    # 规则。
    doc.write_text(
        "# 退货退款政策\n\n## 无理由退货\n\n### 适用范围\n\n自签收之日起 7 天内可申请退货。\n",
        encoding="utf-8",
    )
    records = load_document(doc, settings=make_settings())
    assert len(records) == 1
    r = records[0]
    assert r.category == "退货退款政策 > 无理由退货"
    assert r.questions == "适用范围"
    assert r.section_path == "退货退款政策 > 无理由退货 > 适用范围"
    assert r.content_type == "policy"
    assert r.source_root == "退货退款政策"
    assert r.is_key_clause is True  # 命中「退货」
    assert (
        build_embedding_text(r)
        == "退货退款政策 > 无理由退货\n适用范围\n自签收之日起 7 天内可申请退货。"
    )


def test_single_h1_falls_back_to_h1_as_category(tmp_path):
    doc = tmp_path / "x.md"
    doc.write_text("# 只有标题\n\n正文。\n", encoding="utf-8")
    r = load_document(doc, settings=make_settings())[0]
    assert r.category == "只有标题"


def test_sibling_chunks_get_unique_section_path(tmp_path):
    rows = "\n".join(f"| r{i} | {i} |" for i in range(6))
    doc = tmp_path / "after-sales-manual.md"
    doc.write_text(
        f"# 售后手册\n\n## 时限\n\n| 类型 | 时限 |\n| --- | --- |\n{rows}\n",
        encoding="utf-8",
    )
    records = load_document(doc, settings=make_settings(kb_table_rows_per_chunk=2))
    assert [r.section_path for r in records] == [
        "售后手册 > 时限",
        "售后手册 > 时限 #2",
        "售后手册 > 时限 #3",
    ]
    # questions 保持干净的叶子标题，序号只进 section_path。
    assert [r.questions for r in records] == ["时限", "时限", "时限"]
    assert [r.category for r in records] == ["售后手册", "售后手册", "售后手册"]
    assert [r.content_type for r in records] == ["manual", "manual", "manual"]


def test_faq_skip_rules_keep_three_rows():
    rows = [
        FAQ(id=1, question="退货政策是什么？", answer="A", category="售后"),
        FAQ(id=7, question="运费怎么算？", answer="B", category="物流"),
    ]
    records, skipped = load_faq_records(rows)
    assert [r.questions for r in records] == ["退货政策是什么？"]
    assert records[0].section_path == "FAQ 表 > 售后"
    assert len(skipped) == 1 and "运费怎么算？" in skipped[0]


def test_empty_docs_dir_raises(tmp_path):
    with pytest.raises(EmptyKnowledgeBaseError):
        load_documents(tmp_path, settings=make_settings())


def test_preamble_before_first_heading_falls_back_to_h1_root(tmp_path):
    # Ruling 6: 第一个标题之前的正文 heading_path=()，用文档一级标题当根。
    doc = tmp_path / "preamble.md"
    doc.write_text("开头说明。\n\n# 总则\n\n## 适用范围\n\n正文。\n", encoding="utf-8")
    records = load_document(doc, settings=make_settings())
    assert [r.section_path for r in records] == ["总则", "总则 > 适用范围"]
    preamble = records[0]
    assert preamble.questions == "总则"
    assert preamble.category == ""
    assert preamble.source_root == "总则"
    assert preamble.answer == "开头说明。"


def test_document_without_any_heading_uses_filename_stem(tmp_path):
    doc = tmp_path / "cat-care.md"
    doc.write_text("猫窝要定期清洗。\n", encoding="utf-8")
    r = load_document(doc, settings=make_settings())[0]
    assert r.section_path == "cat-care"
    assert r.questions == "cat-care"
    assert r.category == ""
    assert r.source_root == "cat-care"
    assert r.content_type == "manual"


def test_document_without_h1_uses_first_heading_as_root(tmp_path):
    # Ruling C: 无一级标题时用第一个任意级标题当根（保持 prune 前缀有意义）。
    doc = write_doc(tmp_path, "shipping.md", "## 配送范围\n\n全国大部分地区支持配送。\n")
    records = load_document(doc, settings=make_settings())
    assert len(records) == 1
    r = records[0]
    assert r.source_root == "配送范围"
    assert r.section_path == "配送范围"
    assert r.questions == "配送范围"
    assert r.category == "配送范围"
    assert r.content_type == "manual"


def test_document_root_skips_headings_inside_fenced_code(tmp_path):
    # Ruling B: 围栏代码里的 `# install deps` 不是标题，不能当 source_root。
    doc = write_doc(
        tmp_path,
        "setup.md",
        "```bash\n# install deps\n```\n\n# 安装手册\n\n## 步骤\n\n正文。\n",
    )
    records = load_document(doc, settings=make_settings())
    assert [r.source_root for r in records] == ["安装手册", "安装手册"]
    assert [r.section_path for r in records] == ["安装手册", "安装手册 > 步骤"]


def test_repeated_heading_path_keeps_natural_keys_unique(tmp_path):
    # Ruling A: 同名标题在文档里非连续出现两次，第 2 个叶子节也要拿到新序号，
    # 否则 (content_type, section_path, questions) 会重复、T6/T7 upsert 会覆盖。
    doc = write_doc(
        tmp_path,
        "handbook.md",
        "# 手册\n\n## 常见问题\n\n第一次说明。\n\n"
        "## 配送\n\n配送说明。\n\n## 常见问题\n\n第二次说明。\n",
    )
    records = load_document(doc, settings=make_settings())
    assert [r.section_path for r in records] == [
        "手册 > 常见问题",
        "手册 > 配送",
        "手册 > 常见问题 #2",
    ]
    assert len(set(natural_keys(records))) == len(records)


def test_preamble_and_h1_body_keep_natural_keys_unique(tmp_path):
    # Ruling A: 前言块派生出的 section_path 与 h1 正文块相同，后者必须拿 #2。
    doc = write_doc(tmp_path, "preamble-body.md", "前言说明。\n\n# 总则\n\n总则正文。\n")
    records = load_document(doc, settings=make_settings())
    assert [r.section_path for r in records] == ["总则", "总则 #2"]
    assert [r.category for r in records] == ["", "总则"]
    assert len(set(natural_keys(records))) == len(records)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("returns-policy.md", "policy"),
        ("billing-shipping.md", "policy"),
        ("member-benefits.md", "policy"),
        ("product-faq.md", "faq"),
        ("product-specs.md", "spec"),
        ("after-sales-manual.md", "manual"),
        ("unknown-category.md", "manual"),
    ],
)
def test_content_type_maps_by_filename(tmp_path, filename, expected):
    doc = write_doc(tmp_path, filename, "# 标题\n\n正文。\n")
    assert load_document(doc, settings=make_settings())[0].content_type == expected


@pytest.mark.parametrize(
    "keyword",
    ["运费", "邮费", "保修", "退货", "退款", "时效", "时限", "不支持", "除外", "价保", "赔付", "责任"],
)
def test_is_key_clause_hits_any_keyword_in_answer(tmp_path, keyword):
    doc = write_doc(tmp_path, "policy.md", f"# 政策\n\n## 条款\n\n这里提到{keyword}。\n")
    assert load_document(doc, settings=make_settings())[0].is_key_clause is True


def test_is_key_clause_is_false_without_keyword(tmp_path):
    doc = write_doc(tmp_path, "policy.md", "# 政策\n\n## 会员\n\n会员积分永久有效。\n")
    assert load_document(doc, settings=make_settings())[0].is_key_clause is False


def test_faq_skip_rules_cover_four_conflicts_and_keep_three_rows():
    questions = [
        "退货政策是什么？",
        "怎么申请换货？",
        "商品保修多久？",
        "发票怎么开？",
        "一般多久发货？",
        "客服服务时间是什么？",
        "运费怎么算？",
    ]
    rows = [
        FAQ(id=index, question=question, answer="历史答案。", category="分类")
        for index, question in enumerate(questions, start=1)
    ]
    records, skipped = load_faq_records(rows)

    assert set(FAQ_SKIP_RULES) == {
        "商品保修多久？",
        "发票怎么开？",
        "客服服务时间是什么？",
        "运费怎么算？",
    }
    assert [r.questions for r in records] == [
        "退货政策是什么？",
        "怎么申请换货？",
        "一般多久发货？",
    ]
    assert len(skipped) == 4
    assert skipped[0].startswith("SKIP faq#3 商品保修多久？ → ")
    assert skipped[1].startswith("SKIP faq#4 发票怎么开？ → ")
    assert skipped[2].startswith("SKIP faq#6 客服服务时间是什么？ → ")
    assert skipped[3].startswith("SKIP faq#7 运费怎么算？ → ")
    assert all(r.section_path == "FAQ 表 > 分类" for r in records)
    assert all(r.content_type == "faq" for r in records)
    assert all(r.source_root == "FAQ 表" for r in records)


def test_faq_record_fields_and_key_clause():
    rows = [
        FAQ(
            id=1,
            question="退货政策是什么？",
            answer="商品签收后 7 天内可申请退货。",
            category="售后",
        )
    ]
    [record], skipped = load_faq_records(rows)
    assert skipped == []
    assert record.answer == "商品签收后 7 天内可申请退货。"
    assert record.category == "售后"
    assert record.is_key_clause is True
    assert build_embedding_text(record) == (
        "售后\n退货政策是什么？\n商品签收后 7 天内可申请退货。"
    )


def test_faq_row_without_keyword_is_not_key_clause():
    rows = [FAQ(id=2, question="怎么申请换货？", answer="联系客服登记。", category="售后")]
    [record], _ = load_faq_records(rows)
    assert record.is_key_clause is False


def test_load_documents_globs_markdown_sorted_and_reports_empty_files(tmp_path):
    docs = tmp_path / "kb"
    docs.mkdir()
    (docs / "b-policy.md").write_text("# 乙政策\n\n正文。\n", encoding="utf-8")
    (docs / "a-manual.md").write_text("# 甲手册\n\n正文。\n", encoding="utf-8")
    (docs / "only-headings.md").write_text("# 空文档\n", encoding="utf-8")
    (docs / "notes.txt").write_text("不是 markdown。\n", encoding="utf-8")

    records, skipped = load_documents(docs, settings=make_settings())
    assert [r.source_root for r in records] == ["甲手册", "乙政策"]
    assert len(skipped) == 1 and "only-headings.md" in skipped[0]


def test_load_documents_missing_directory_raises(tmp_path):
    with pytest.raises(EmptyKnowledgeBaseError):
        load_documents(tmp_path / "missing", settings=make_settings())


def test_load_documents_with_only_empty_documents_raises(tmp_path):
    docs = tmp_path / "kb"
    docs.mkdir()
    (docs / "only-headings.md").write_text("# 空文档\n", encoding="utf-8")
    with pytest.raises(EmptyKnowledgeBaseError):
        load_documents(docs, settings=make_settings())


def test_load_document_reads_chunk_limits_from_settings(tmp_path):
    doc = write_doc(
        tmp_path,
        "returns-policy.md",
        "# 退货政策\n\n## 退货条件\n\n" + "退货说明。" * 6,
    )
    records = load_document(
        doc,
        settings=make_settings(kb_chunk_max_chars=20, kb_chunk_overlap_chars=5),
    )
    assert len(records) >= 2
    assert records[1].section_path == "退货政策 > 退货条件 #2"
    assert all(r.questions == "退货条件" for r in records)


def test_load_document_does_not_mutate_the_source_file(tmp_path):
    doc = write_doc(tmp_path, "product-specs.md", "# 规格\n\n## 型号\n\n- 型号:A1\n")
    before = doc.read_bytes()
    load_document(doc, settings=make_settings())
    assert doc.read_bytes() == before
