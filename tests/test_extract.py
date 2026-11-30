"""Unit tests for the layout-aware extractor in ``aiolocal/extract.py``.

These tests use small synthetic pages plus ``test.pdf`` (the real exam paper at
the project root) when it is available, so they run offline without docling or
MinerU installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aiolocal.extract import (
    LayoutDocument,
    Line,
    PageLayout,
    PageResult,
    _clean_math,
    _garbled_math,
    _mineru_from_zip,
    blocks_for,
    flags_for,
    furniture,
    is_furniture,
    merge_pages,
    needs_vision,
    parse_docling_json,
    parse_mineru_content_list,
    parse_mineru_middle_json,
    read_page,
    render_markdown,
)

PDF = Path("test.pdf")


def _line(text, x0=50.0, y0=100.0, x1=200.0, y1=110.0, size=10.0):
    return Line(text=text, x0=x0, y0=y0, x1=x1, y1=y1, size=size)


# ------------------------------------------------------------------ bands / cells


def test_bands_merge_same_line():
    from aiolocal.extract import _bands

    # Two glyph runs at slightly different baselines belong to one visual line.
    chars = [
        (10, 100, 30, 106, "H"),
        (30, 101, 45, 107, "i"),
        (10, 120, 30, 126, "B"),
    ]
    bands = _bands(chars)
    assert len(bands) == 2
    merged = next(b for b in bands if len(b["chars"]) == 2)
    texts = "".join(c[4] for c in sorted(merged["chars"], key=lambda c: c[0]))
    assert texts == "Hi"


def test_cells_splits_table_columns():
    from aiolocal.extract import _cells

    chars = [
        (50, 100, 90, 106, "A"),
        (50, 100, 90, 106, "d"),
        (50, 100, 90, 106, "u"),
        (50, 100, 90, 106, "l"),
        (50, 100, 90, 106, "t"),
        (150, 100, 180, 106, "$"),
        (150, 100, 180, 106, "2"),
        (150, 100, 180, 106, "6"),
    ]
    texts, starts = _cells(chars)
    assert texts == ("Adult", "$26")
    assert len(starts) == 2


def test_cells_reinserts_word_spaces():
    from aiolocal.extract import _cells

    # A gap between WORD_GAP and CELL_GAP becomes a space inside one cell.
    chars = [
        (50, 100, 60, 106, "C"),
        (50, 100, 60, 106, "h"),
        (50, 100, 60, 106, "i"),
        (50, 100, 60, 106, "l"),
        (50, 100, 60, 106, "d"),
        (66, 100, 76, 106, "("),
        (66, 100, 76, 106, "A"),
        (66, 100, 76, 106, "g"),
        (66, 100, 76, 106, "e"),
        (66, 100, 76, 106, ")"),
    ]
    texts, _ = _cells(chars)
    assert texts == ("Child (Age)",)


# ----------------------------------------------------------- furniture detection


def test_is_furniture_running_header():
    layout = PageLayout(page_no=1, width=595.0, height=842.0)
    running = {"page # of #"}
    line = _line("Page 3 of 584", x0=50, y0=20, x1=150, y1=30)
    assert is_furniture(line, running, layout) is True


def test_is_furniture_not_body():
    layout = PageLayout(page_no=1, width=595.0, height=842.0)
    running = {"completely unrelated header"}
    line = _line("UCLES 93 4024/22", x0=50, y0=400, x1=250, y1=410)
    assert is_furniture(line, running, layout) is False


def test_furniture_needs_repetition():
    pages = {
        1: [_line("Page 1 of 584")],
        2: [_line("Page 2 of 584")],
        3: [_line("Page 3 of 584")],
        4: [_line("unrelated body text here")],
    }
    found = furniture(pages)
    assert any("page" in s and "#" in s for s in found)


# ----------------------------------------------------------- block classification


def test_blocks_for_question_and_table():
    layout = PageLayout(page_no=1, width=595.0, height=842.0)
    layout.lines = [
        _line("1 The table below shows the cost to visit a zoo.", x0=50),
        _line("Adult   $26.00", x0=204),
        _line("Child   $15.50", x0=204),
        _line("(a) On 30th April, the family visits.", x0=73),
        _line("Calculate the total cost.", x0=73),
    ]
    # Two rows share a cell anchor -> a table.
    layout.lines[1].cells = ("Adult", "$26.00")
    layout.lines[1].cell_x = (50.0, 150.0)
    layout.lines[2].cells = ("Child", "$15.50")
    layout.lines[2].cell_x = (50.0, 150.0)
    blocks = blocks_for(layout, set())
    kinds = [b["kind"] for b in blocks]
    assert "table" in kinds


def test_blocks_for_heading_by_size():
    layout = PageLayout(page_no=1, width=595.0, height=842.0)
    body = [_line("body text line", size=10.0) for _ in range(6)]
    layout.lines = [_line("SECTION A", size=14.0)] + body
    blocks = blocks_for(layout, set())
    assert blocks[0]["kind"] == "heading"
    assert blocks[1]["kind"] == "text"


def test_blocks_for_figure_flag():
    layout = PageLayout(page_no=1, width=595.0, height=842.0, figure_area=0.15)
    layout.lines = [_line("a line of text")]
    blocks = blocks_for(layout, set())
    assert any(b["kind"] == "figure" for b in blocks)


# ----------------------------------------------------------- markdown rendering


def test_render_markdown_question():
    blocks = [
        {"kind": "question", "number": 3, "text": "Calculate p.", "page_no": 1},
        {
            "kind": "table",
            "rows": [["Adult", "$26"], ["Child", "$15"]],
            "page_no": 1,
        },
    ]
    md = render_markdown(blocks)
    assert "### Q3. Calculate p." in md
    assert "| Adult | $26 |" in md
    # A Markdown table needs its separator directly under the header and no
    # blank line between rows.
    table = md.split("\n\n")[1]
    assert table.splitlines()[0] == "| Adult | $26 |"
    assert table.splitlines()[1] == "| --- | --- |"
    assert table.splitlines()[2] == "| Child | $15 |"


def test_blocks_for_cover_page_has_no_invented_question():
    layout = PageLayout(page_no=1, width=595.0, height=842.0)
    layout.lines = [
        _line("Cambridge Ordinary Level", x0=50),
        _line("MATHEMATICS (SYLLABUS D) 4024/22", x0=50),
        _line("Paper 2 May/June 2019", x0=50),
        _line("2 hours 30 minutes", x0=50),
        _line("READ THESE INSTRUCTIONS FIRST", x0=50),
        _line("Answer all questions.", x0=50),
    ]
    blocks = blocks_for(layout, set())
    assert [b["kind"] for b in blocks] == ["text"] * len(layout.lines)
    assert not any(b["kind"] == "question" for b in blocks)


def test_render_markdown_figure():
    blocks = [{"kind": "figure", "area": 0.12, "page_no": 1}]
    md = render_markdown(blocks)
    assert "Figure on this page" in md


def test_render_markdown_uses_a_figure_caption_when_present():
    blocks = [{"kind": "figure", "area": 0.12, "caption": "Parabola opening upwards"}]
    assert render_markdown(blocks) == "> Figure: Parabola opening upwards"


# ----------------------------------------------------------- needs_vision


def test_needs_vision_sparse_text():
    page = PageResult(page_no=1, markdown="hi", source="native")
    assert needs_vision(page, "auto") is True


def test_needs_vision_off():
    page = PageResult(page_no=1, markdown="", source="native")
    assert needs_vision(page, "off") is False


def test_needs_vision_figure_threshold():
    rich = PageResult(
        page_no=1, markdown="x" * 500, source="native", flags={"figure_area": 0.05}
    )
    assert needs_vision(rich, "auto") is False  # below 10%
    assert needs_vision(rich, "all") is True  # above 2%
    assert needs_vision(rich, "off") is False


# ----------------------------------------------------------- external parser import


def test_parse_docling_json_minimal():
    data = {
        "pages": [{"page_no": 1}],
        "texts": [
            {
                "text": "Hello world",
                "prov": [{"page_no": 1, "bbox": {"t": 100, "l": 50}, "coord_origin": "top-left"}],
            }
        ],
    }
    results = parse_docling_json(data)
    assert results is not None
    assert 1 in results
    assert results[1].source == "docling"


def test_parse_docling_json_table():
    data = {
        "pages": [{"page_no": 1}],
        "tables": [
            {
                "text": "",
                "prov": [{"page_no": 1, "bbox": {}, "coord_origin": "top-left"}],
                "data": {
                    "grid": [
                        {"cells": [{"text": "A"}, {"text": "1"}]},
                        {"cells": [{"text": "B"}, {"text": "2"}]},
                    ]
                },
            }
        ],
    }
    results = parse_docling_json(data)
    assert results is not None
    table = [b for b in results[1].blocks if b["kind"] == "table"][0]
    assert table["rows"] == [["A", "1"], ["B", "2"]]


def test_parse_mineru_content_list():
    data = [
        {"page_idx": 0, "type": "heading", "text": "Section A"},
        {"page_idx": 0, "type": "table", "text": "", "table_body": "<tr><td>A</td><td>1</td></tr>"},
        {"page_idx": 1, "type": "text", "text": "page two body"},
    ]
    results = parse_mineru_content_list(data)
    assert results is not None
    assert 1 in results and 2 in results
    assert results[1].source == "mineru"
    assert results[1].blocks[0]["kind"] == "heading"
    assert results[2].blocks[0]["kind"] == "text"


# ---------------------------------------------------------- MinerU middle JSON
_MIDDLE_JSON = {
    "metadata": {"file_suffix": "pdf"},
    "pages": [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "type": "header",
                    "index": 0,
                    "bbox": [0.4, 0.05, 0.6, 0.08],
                    "content": [{"type": "text", "content": "Running header"}],
                },
                {
                    "type": "paragraph_title",
                    "index": 1,
                    "bbox": [0.1, 0.1, 0.9, 0.14],
                    "level": 2,
                    "content": [{"type": "text", "content": "Section A"}],
                },
                {
                    "type": "text",
                    "index": 2,
                    "bbox": [0.1, 0.16, 0.9, 0.3],
                    "content": [
                        {"type": "text", "content": "Solve "},
                        {"type": "equation_inline", "content": "x^2 + 3x"},
                        {"type": "text", "content": " for x."},
                    ],
                },
                {
                    "type": "table",
                    "index": 3,
                    "bbox": [0.1, 0.32, 0.5, 0.5],
                    "content": [
                        {
                            "type": "table_caption",
                            "content": [{"type": "text", "content": "Table 1"}],
                        },
                        {
                            "type": "table_body",
                            "content": "<table><tr><td>A</td><td>1</td></tr>"
                            "<tr><td>B</td><td>2</td></tr></table>",
                        },
                    ],
                },
                {
                    "type": "image",
                    "index": 4,
                    "bbox": [0.55, 0.32, 0.9, 0.6],
                    "content": [
                        {
                            "type": "image_caption",
                            "content": [{"type": "text", "content": "Figure 2: a parabola"}],
                        },
                        {"type": "image_body", "content": "", "image_path": "images/fig2.jpg"},
                    ],
                },
                {
                    "type": "equation",
                    "index": 5,
                    "bbox": [0.1, 0.62, 0.4, 0.7],
                    "content": "E = mc^2",
                },
                {
                    "type": "list",
                    "index": 6,
                    "bbox": [0.1, 0.72, 0.9, 0.9],
                    "content": [
                        {
                            "type": "text",
                            "content": [{"type": "text", "content": "first"}],
                        },
                        {
                            "type": "list",
                            "content": [
                                {
                                    "type": "text",
                                    "content": [{"type": "text", "content": "nested"}],
                                }
                            ],
                        },
                    ],
                },
            ],
        },
        {"page_idx": 1, "blocks": []},
        {"page_idx": -1, "blocks": []},
    ],
}


def test_parse_mineru_middle_json_blocks():
    results = parse_mineru_middle_json(_MIDDLE_JSON)
    assert results is not None
    assert set(results) == {1}
    page = results[1]
    assert page.source == "mineru"
    kinds = [b["kind"] for b in page.blocks]
    # A running header is page furniture, not body content.
    assert kinds == ["heading", "text", "table", "figure", "equation", "text"]
    assert page.blocks[0]["text"] == "Section A"
    assert page.blocks[0]["level"] == 2
    # Inline equations survive as text inside the paragraph.
    assert page.blocks[1]["text"] == "Solve x^2 + 3x for x."
    assert page.blocks[2]["rows"] == [["A", "1"], ["B", "2"]]
    assert page.blocks[2]["caption"] == "Table 1"
    figure = page.blocks[3]
    assert figure["caption"] == "Figure 2: a parabola"
    assert figure["image_path"] == "images/fig2.jpg"
    # Area comes from the normalised bbox.
    assert figure["area"] == pytest.approx((0.9 - 0.55) * (0.6 - 0.32), abs=1e-4)
    assert page.blocks[4]["text"] == "E = mc^2"
    assert page.blocks[5]["text"] == "- first\n  - nested"
    # bbox is preserved for the block merge.
    assert page.blocks[1]["bbox"] == [0.1, 0.16, 0.9, 0.3]


def test_parse_mineru_middle_json_rejects_other_shapes():
    assert parse_mineru_middle_json(None) is None
    assert parse_mineru_middle_json([]) is None
    assert parse_mineru_middle_json({"pages": []}) is None
    assert parse_mineru_middle_json({"pages": [{"page_idx": 0, "blocks": []}]}) is None


def test_mineru_from_zip_prefers_middle_json(tmp_path: Path):
    import json
    import zipfile

    archive = tmp_path / "result.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(
            "content_list.json",
            json.dumps([{"page_idx": 0, "type": "text", "text": "legacy"}]),
        )
        bundle.writestr("middle_json.json", json.dumps(_MIDDLE_JSON))
        bundle.writestr("markdown.md", "# ignored")
    results = _mineru_from_zip(archive)
    assert results is not None
    assert results[1].source == "mineru"
    assert any(b["kind"] == "table" for b in results[1].blocks)


def test_mineru_from_zip_falls_back_to_content_list(tmp_path: Path):
    import json
    import zipfile

    archive = tmp_path / "result.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(
            "content_list.json",
            json.dumps([{"page_idx": 0, "type": "text", "text": "legacy page"}]),
        )
    results = _mineru_from_zip(archive)
    assert results is not None
    assert results[1].blocks[0]["text"] == "legacy page"


def test_mineru_from_zip_rejects_a_corrupt_archive(tmp_path: Path):
    archive = tmp_path / "result.zip"
    archive.write_bytes(b"not a zip")
    assert _mineru_from_zip(archive) is None


def test_parse_mineru_content_list_reads_text_level_as_heading():
    results = parse_mineru_content_list(
        [{"page_idx": 0, "type": "text", "text": "Chapter 1", "text_level": 1}]
    )
    assert results is not None
    assert results[1].blocks[0]["kind"] == "heading"
    assert results[1].blocks[0]["level"] == 1


def test_merge_pages_prefers_external_when_richer():
    native = {
        1: PageResult(page_no=1, markdown="short", source="native", blocks=[]),
        2: PageResult(page_no=2, markdown="x" * 500, source="native", blocks=[]),
    }
    external = {
        1: PageResult(
            page_no=1,
            markdown="x" * 1000,
            source="docling",
            blocks=[{"kind": "table", "rows": [["a", "b"]]}],
        ),
        2: PageResult(page_no=2, markdown="tiny", source="docling", blocks=[]),
    }
    merged = merge_pages(native, external)
    assert merged[1].source == "docling"  # richer
    assert merged[2].source == "native"  # external not richer


# --------------------------------------------------------------- block merging


def _native_page(blocks):
    return PageResult(
        page_no=1, markdown=render_markdown(blocks), source="native", blocks=blocks
    )


def test_merge_keeps_native_text_and_takes_the_external_diagram():
    """The real failure: a diagram described in twelve words lost on char count."""
    native = _native_page(
        [
            {"kind": "text", "text": "The graph shows y = x^2.", "bbox": [0.1, 0.1, 0.9, 0.2]},
            {"kind": "figure", "area": 0.35},
        ]
    )
    external = PageResult(
        page_no=1,
        markdown="> Figure",
        source="mineru",
        blocks=[
            {
                "kind": "figure",
                "area": 0.35,
                "caption": "Parabola opening upwards",
                "bbox": [0.2, 0.3, 0.8, 0.7],
            }
        ],
    )
    merged = merge_pages({1: native}, {1: external})[1]
    assert merged.source == "hybrid"
    kinds = [b["kind"] for b in merged.blocks]
    assert kinds.count("figure") == 1
    assert merged.blocks[0]["text"] == "The graph shows y = x^2."
    assert any(b.get("caption") == "Parabola opening upwards" for b in merged.blocks)


def test_merge_prefers_the_external_page_when_native_has_only_a_figure():
    """A native page with a diagram and no text must not lose the description."""
    native = PageResult(
        page_no=1,
        markdown="> Figure on this page (vector drawing, 35% of the page).",
        source="native",
        blocks=[{"kind": "figure", "area": 0.35}],
    )
    external = PageResult(
        page_no=1,
        markdown="> Figure",
        source="mineru",
        blocks=[
            {
                "kind": "figure",
                "area": 0.35,
                "caption": "Parabola opening upwards",
                "bbox": [0.2, 0.3, 0.8, 0.7],
            }
        ],
    )
    merged = merge_pages({1: native}, {1: external})[1]
    assert merged.source == "mineru"
    assert "Parabola opening upwards" in merged.markdown


def test_merge_drops_native_cells_inside_an_external_table():
    native = _native_page(
        [
            {"kind": "text", "text": "A 1", "bbox": [0.1, 0.2, 0.5, 0.28]},
            {"kind": "text", "text": "B 2", "bbox": [0.1, 0.28, 0.5, 0.36]},
            {"kind": "text", "text": "Body text below the table.", "bbox": [0.1, 0.6, 0.9, 0.7]},
        ]
    )
    external = PageResult(
        page_no=1,
        markdown="| A | 1 |",
        source="mineru",
        blocks=[
            {
                "kind": "table",
                "rows": [["A", "1"], ["B", "2"]],
                "bbox": [0.1, 0.18, 0.5, 0.38],
            }
        ],
    )
    merged = merge_pages({1: native}, {1: external})[1]
    kinds = [b["kind"] for b in merged.blocks]
    assert kinds.count("table") == 1
    assert "A 1" not in merged.markdown
    assert "B 2" not in merged.markdown
    assert "Body text below the table." in merged.markdown


def test_merge_uses_external_text_when_the_native_layer_is_empty():
    """A scanned page has drawings but no text blocks: take the OCR text."""
    native = PageResult(page_no=1, markdown="", source="native", blocks=[])
    external = PageResult(
        page_no=1,
        markdown="Scanned paragraph",
        source="mineru",
        blocks=[{"kind": "text", "text": "Scanned paragraph", "bbox": [0.1, 0.1, 0.9, 0.3]}],
    )
    merged = merge_pages({1: native}, {1: external})[1]
    assert merged.source == "mineru"
    assert "Scanned paragraph" in merged.markdown


def test_merge_falls_back_when_the_external_parser_has_no_boxes():
    """Docling output without page sizes still uses the old char heuristic."""
    native = PageResult(page_no=1, markdown="short", source="native", blocks=[])
    external = PageResult(
        page_no=1,
        markdown="x" * 1000,
        source="docling",
        blocks=[{"kind": "text", "text": "x" * 1000}],
    )
    merged = merge_pages({1: native}, {1: external})[1]
    assert merged.source == "docling"


def test_merge_does_not_duplicate_text_both_parsers_found():
    native = _native_page(
        [{"kind": "text", "text": "Same paragraph.", "bbox": [0.1, 0.1, 0.9, 0.2]}]
    )
    external = PageResult(
        page_no=1,
        markdown="Same paragraph.",
        source="mineru",
        blocks=[{"kind": "text", "text": "Same paragraph.", "bbox": [0.1, 0.1, 0.9, 0.2]}],
    )
    merged = merge_pages({1: native}, {1: external})[1]
    assert merged.markdown.count("Same paragraph.") == 1


def test_docling_bbox_is_normalised_from_pdf_points():
    from aiolocal.extract import _docling_bbox

    # BOTTOMLEFT origin: t=700 is near the top of a 800pt page.
    box = _docling_bbox({"l": 100, "r": 300, "t": 700, "b": 680}, (500.0, 800.0), False)
    assert box == [0.2, 0.125, 0.6, 0.15]
    # TOPLEFT origin: t is already measured from the top.
    box = _docling_bbox({"l": 50, "r": 100, "t": 80, "b": 100}, (500.0, 800.0), True)
    assert box == [0.1, 0.1, 0.2, 0.125]
    assert _docling_bbox({"l": 0, "r": 0, "t": 0, "b": 0}, (500.0, 800.0), True) is None


# ----------------------------------------------------------- real PDF integration


@pytest.mark.skipif(not PDF.exists(), reason="test.pdf not present")
def test_read_page_real_pdf():
    with LayoutDocument(str(PDF)) as doc:
        result = doc.native_page(2)
    assert result.source == "native"
    assert result.chars > 0
    assert result.flags["chars"] > 0


@pytest.mark.skipif(not PDF.exists(), reason="test.pdf not present")
def test_needs_vision_blank_page():
    with LayoutDocument(str(PDF)) as doc:
        # Page 78 is a blank page in test.pdf -> sparse -> vision needed.
        result = doc.native_page(78)
    assert needs_vision(result, "auto") is True


# ------------------------------------------------------------- math / images
def test_garbled_math_line_is_detected():
    """A symbolic-font inequality reads like "-32 1 x G"; flag it for vision."""
    assert _garbled_math([_line("Represent the inequality -32 1 x G on the number line")])


def test_good_math_line_is_not_flagged():
    assert not _garbled_math([_line("Solve 3x + 2 = 11 and show your working")])
    assert not _garbled_math([_line("The diagram shows a triangle OPQ")])


def test_flags_for_marks_garbled_math():
    layout = PageLayout(page_no=1, width=500, height=700)
    layout.lines.append(_line("Find the 3 inequalities that define -32 1 x G"))
    flags = flags_for(layout, [])
    assert flags["math_garbled"] is True


def test_needs_vision_flags_garbled_math_even_with_clean_prose():
    page = PageResult(
        page_no=1,
        markdown="Plenty of clear prose " * 40,
        source="native",
        flags={"chars": 900, "math_garbled": True},
    )
    assert needs_vision(page, "auto") is True


def test_needs_vision_flags_a_pure_embedded_image():
    page = PageResult(
        page_no=1,
        markdown="Plenty of clear prose " * 40,
        source="native",
        flags={"chars": 900, "image_area": 0.2, "image_objects": 1},
    )
    assert needs_vision(page, "auto") is True


def test_clean_math_normalises_unicode_dashes():
    assert _clean_math("\u201332 \u2212 1") == "-32 - 1"
