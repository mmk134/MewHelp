import logging
from dataclasses import FrozenInstanceError

import pytest

from app.knowledge.chunker import split_markdown
from app.knowledge.models import SectionChunk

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


def test_section_chunk_defaults_and_is_frozen():
    chunk = SectionChunk(heading_path=("一级",), text="正文")
    assert chunk.is_table is False
    assert chunk.table_header is None
    with pytest.raises(FrozenInstanceError):
        chunk.text = "改"  # type: ignore[misc]


def test_headings_become_sections_with_paths():
    chunks = split_markdown(DOC, max_chars=600, overlap_chars=80, table_rows_per_chunk=10)
    assert [c.heading_path for c in chunks] == [
        ("售后手册", "常见问题处理时限"),
        ("售后手册", "保修说明"),
    ]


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
    assert chunks[0].text[-40:].endswith("。")


def test_unpunctuated_long_block_hard_splits():
    chunks = split_markdown(
        "# 长文\n\n" + "啊" * 500, max_chars=100, overlap_chars=20, table_rows_per_chunk=6
    )
    assert "".join(c.text for c in chunks).count("啊") >= 500


def test_heading_without_body_produces_no_chunk():
    chunks = split_markdown(
        "# A\n\n## B\n\n正文\n", max_chars=600, overlap_chars=80, table_rows_per_chunk=6
    )
    assert len(chunks) == 1 and chunks[0].heading_path == ("A", "B")


def test_table_without_separator_falls_back_to_paragraph(caplog):
    with caplog.at_level(logging.WARNING):
        chunks = split_markdown(
            "# T\n\n| a | b |\n| 1 | 2 |\n",
            max_chars=600,
            overlap_chars=80,
            table_rows_per_chunk=1,
        )
    assert all(not c.is_table for c in chunks)
    assert "| a | b |" in chunks[0].text
    assert caplog.records


def test_deep_heading_path_keeps_only_leaf_body():
    text = """# 退货退款政策

## 无理由退货

### 适用范围

自签收之日起 7 天内支持无理由退货。
"""
    chunks = split_markdown(text, max_chars=600, overlap_chars=80, table_rows_per_chunk=6)
    assert len(chunks) == 1
    assert chunks[0].heading_path == ("退货退款政策", "无理由退货", "适用范围")
    assert chunks[0].text == "自签收之日起 7 天内支持无理由退货。"
    assert chunks[0].is_table is False


def test_table_rows_split_without_loss_or_duplication():
    rows = [f"| 项目{i} | 说明{i} | 时限{i} |" for i in range(1, 13)]
    doc = (
        "# 售后手册\n\n## 处理时限\n\n"
        "| 问题类型 | 首次响应 | 处理时限 |\n| --- | --- | --- |\n"
        + "\n".join(rows)
        + "\n"
    )
    chunks = split_markdown(
        doc, max_chars=600, overlap_chars=80, table_rows_per_chunk=6
    )
    tables = [c for c in chunks if c.is_table]
    assert len(tables) == 2
    assert all(c.heading_path == ("售后手册", "处理时限") for c in tables)
    assert tables[0].table_header == "| 问题类型 | 首次响应 | 处理时限 |\n| --- | --- | --- |"
    assert tables[0].text.startswith("表：处理时限\n")
    for chunk in tables:
        title, header, separator, *body_rows = chunk.text.splitlines()
        assert title == "表：处理时限"
        assert header == "| 问题类型 | 首次响应 | 处理时限 |"
        assert separator == "| --- | --- | --- |"
        assert 0 < len(body_rows) <= 6
    first_text = tables[0].text
    second_text = tables[1].text
    for row in rows[:6]:
        assert row in first_text
        assert row not in second_text
    for row in rows[6:]:
        assert row in second_text
        assert row not in first_text
    all_table_text = first_text + "\n" + second_text
    for row in rows:
        assert all_table_text.count(row) == 1


def test_small_table_is_emitted_whole_with_header_metadata():
    chunks = split_markdown(DOC, max_chars=600, overlap_chars=80, table_rows_per_chunk=10)
    assert chunks[0].is_table is True
    assert chunks[0].table_header == "| 问题类型 | 首次响应 | 处理时限 |\n| --- | --- | --- |"
    assert "退款" in chunks[0].text and "换货" in chunks[0].text and "维修" in chunks[0].text


def test_section_with_text_table_text_keeps_document_order():
    doc = """# 汇总

前文说明。

| 项目 | 数量 |
| --- | --- |
| 猫粮 | 2 |

后文说明。
"""
    chunks = split_markdown(doc, max_chars=600, overlap_chars=80, table_rows_per_chunk=6)
    assert [c.is_table for c in chunks] == [False, True, False]
    assert [c.heading_path for c in chunks] == [("汇总",)] * 3
    assert chunks[0].text == "前文说明。"
    assert chunks[1].text.startswith("表：汇总\n")
    assert chunks[2].text == "后文说明。"


def test_overlap_is_a_whole_sentence_suffix_of_previous_chunk():
    sentence = "第一句话说清楚状况。"
    chunks = split_markdown(
        "# 政策\n\n" + sentence * 40,
        max_chars=120,
        overlap_chars=40,
        table_rows_per_chunk=6,
    )
    assert len(chunks) == 5
    assert all(len(c.text) <= 120 for c in chunks)
    assert chunks[0].text[-40:] == sentence * 4
    for chunk in chunks:
        assert chunk.text.startswith(sentence)
        assert chunk.text.endswith("。")
    for previous, following in zip(chunks, chunks[1:]):
        assert following.text.startswith(previous.text[-40:])


def test_overlap_tail_mid_sentence_moves_forward_to_next_sentence_start():
    sentence = "一二三四五六。"  # 7 chars
    chunks = split_markdown(
        "# T\n\n" + sentence * 14,
        max_chars=50,
        overlap_chars=20,
        table_rows_per_chunk=6,
    )
    assert len(chunks) >= 2
    assert all(len(c.text) <= 50 for c in chunks)
    for chunk in chunks:
        assert chunk.text.startswith(sentence)
        assert chunk.text.endswith("。")
    # the 20-char tail of chunk 0 starts mid-sentence, so overlap is trimmed back
    # to the last two whole sentences (14 chars), never a half sentence.
    assert not chunks[0].text[-20:].startswith(sentence)
    assert chunks[0].text[-14:] == sentence * 2
    assert chunks[1].text.startswith(sentence * 2)


def test_unpunctuated_input_splits_without_loss_or_overlap(caplog):
    body = "啊" * 500
    with caplog.at_level(logging.WARNING):
        chunks = split_markdown(
            "# 长文\n\n" + body, max_chars=100, overlap_chars=20, table_rows_per_chunk=6
        )
    assert "".join(c.text for c in chunks) == body
    assert [len(c.text) for c in chunks] == [100, 100, 100, 100, 100]
    assert any("hard" in record.message.lower() for record in caplog.records)


def test_no_overlap_when_previous_tail_has_no_sentence_boundary():
    chunks = split_markdown(
        "# 长文\n\n" + "甲" * 60 + "\n\n" + "乙" * 20,
        max_chars=60,
        overlap_chars=20,
        table_rows_per_chunk=6,
    )
    assert [c.text for c in chunks] == ["甲" * 60, "乙" * 20]


def test_sentence_terminators_cover_fullwidth_and_halfwidth():
    chunks = split_markdown(
        "# T\n\nAlpha!Beta?Gamma;Delta",
        max_chars=10,
        overlap_chars=0,
        table_rows_per_chunk=6,
    )
    assert [c.text for c in chunks] == ["Alpha!", "Beta?", "Gamma;", "Delta"]


def test_fenced_code_block_is_kept_whole_and_not_reinterpreted():
    code = "```python\n" + "\n".join(
        f"value_{index} = {index} * 10" for index in range(12)
    ) + "\n```"
    chunks = split_markdown(
        "# 代码\n\n" + code + "\n", max_chars=40, overlap_chars=10, table_rows_per_chunk=6
    )
    assert len(chunks) == 1
    assert chunks[0].text == code
    assert chunks[0].heading_path == ("代码",)
    assert chunks[0].is_table is False


def test_markdown_like_lines_inside_fence_are_not_parsed():
    text = """# 代码

```
# 不是标题
| a | b |
| --- | --- |
本行有正文。
```
"""
    chunks = split_markdown(text, max_chars=600, overlap_chars=80, table_rows_per_chunk=6)
    assert len(chunks) == 1
    assert chunks[0].heading_path == ("代码",)
    assert chunks[0].is_table is False
    assert "# 不是标题" in chunks[0].text
    assert "| --- | --- |" in chunks[0].text


def test_list_block_keeps_each_item_on_its_own_line():
    text = "# 清单\n\n- 型号:MH-LP100\n- 容量:9L\n- 供电:220V\n"
    chunks = split_markdown(text, max_chars=600, overlap_chars=80, table_rows_per_chunk=6)
    assert len(chunks) == 1
    assert chunks[0].text == "- 型号:MH-LP100\n- 容量:9L\n- 供电:220V"


def test_paragraph_block_keeps_soft_line_breaks():
    text = "# 段落\n\n第一行\n第二行\n"
    chunks = split_markdown(text, max_chars=600, overlap_chars=80, table_rows_per_chunk=6)
    assert len(chunks) == 1
    assert chunks[0].text == "第一行\n第二行"


def test_overlap_after_hard_split_does_not_prepend_sentence_fragment():
    code = "```\n" + "ABCDEFGHIJ" * 12 + "\n```"
    chunks = split_markdown(
        "# T\n\n" + "啊" * 101 + "。\n\n" + code,
        max_chars=100,
        overlap_chars=80,
        table_rows_per_chunk=6,
    )
    # the 102-char unpunctuated sentence is hard-split, and the code block gets
    # no overlap prefix because the hard-split tail has no sentence boundary
    assert [c.text for c in chunks] == ["啊" * 100, "啊。", code]


def test_overlap_trimmed_to_fit_budget_still_starts_on_a_whole_sentence():
    chunks = split_markdown(
        "# T\n\n甲。乙。\n\n丙。丁。戊。",
        max_chars=10,
        overlap_chars=8,
        table_rows_per_chunk=6,
    )
    assert [c.text for c in chunks] == ["甲。乙。", "乙。\n\n丙。丁。戊。"]
    assert all(len(c.text) <= 10 for c in chunks)


def test_empty_and_heading_only_documents_produce_no_chunks():
    assert split_markdown("", max_chars=600, overlap_chars=80, table_rows_per_chunk=6) == []
    assert (
        split_markdown(
            "# A\n\n## B\n\n### C\n", max_chars=600, overlap_chars=80, table_rows_per_chunk=6
        )
        == []
    )


def test_invalid_limits_are_rejected():
    with pytest.raises(ValueError):
        split_markdown(
            "# T\n\n正文", max_chars=0, overlap_chars=0, table_rows_per_chunk=1
        )
    with pytest.raises(ValueError):
        split_markdown(
            "# T\n\n正文", max_chars=10, overlap_chars=0, table_rows_per_chunk=0
        )


def test_preamble_before_first_heading_uses_empty_path():
    chunks = split_markdown(
        "开场白。\n\n# A\n\n正文。\n",
        max_chars=600,
        overlap_chars=80,
        table_rows_per_chunk=6,
    )
    assert [c.heading_path for c in chunks] == [(), ("A",)]
    assert [c.text for c in chunks] == ["开场白。", "正文。"]
