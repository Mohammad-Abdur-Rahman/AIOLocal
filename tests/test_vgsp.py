from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageDraw

from aiolocal.extract import PageResult
from aiolocal import vgsp


def _page_image() -> bytes:
    """A white page with one dark rectangle (a figure) off the text area."""
    image = Image.new("RGB", (400, 600), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((100, 200, 250, 320), fill="black")
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def test_covered_boxes_only_uses_text_layer_kinds():
    blocks = [
        {"kind": "text", "bbox": [0.1, 0.1, 0.9, 0.2]},
        {"kind": "table", "bbox": [0.1, 0.3, 0.9, 0.5]},
        {"kind": "heading", "bbox": [0.1, 0.0, 0.5, 0.05]},
        {"kind": "figure", "area": 0.2},
        {"kind": "text", "bbox": None},
    ]

    boxes = vgsp.covered_boxes(blocks)

    assert boxes == [
        (0.1, 0.1, 0.9, 0.2),
        (0.1, 0.3, 0.9, 0.5),
        (0.1, 0.0, 0.5, 0.05),
    ]


def test_plan_crops_finds_the_leftover_figure():
    image = _page_image()
    # A text block over the top strip does not cover the rectangle.
    blocks = [{"kind": "text", "text": "header", "bbox": [0.0, 0.0, 1.0, 0.08]}]

    crops = vgsp.plan_crops(image, blocks)

    assert len(crops) == 1
    x0, y0, x1, y1 = crops[0]["bbox"]
    assert abs(x0 - 0.25) < 0.06
    assert abs(y0 - 0.333) < 0.06
    assert abs(x1 - 0.625) < 0.06
    assert abs(y1 - 0.533) < 0.06


def test_plan_crops_ignores_regions_already_covered():
    image = _page_image()
    # The text layer claims the whole rectangle's area.
    blocks = [{"kind": "text", "text": "already read", "bbox": [0.2, 0.3, 0.7, 0.56]}]

    assert vgsp.plan_crops(image, blocks) == []


def test_plan_crops_returns_a_blank_page_with_nothing():
    image = BytesIO()
    Image.new("RGB", (400, 600), "white").save(image, format="PNG")

    assert vgsp.plan_crops(image.getvalue(), []) == []


def test_plan_crops_reads_a_dark_page_with_light_ink():
    """A dark-mode page must be thresholded relative to its own background."""
    image = Image.new("RGB", (400, 600), (20, 24, 30))
    draw = ImageDraw.Draw(image)
    draw.rectangle((100, 200, 250, 320), outline=(235, 240, 250), width=3)
    out = BytesIO()
    image.save(out, format="PNG")

    level, dark = vgsp._background_level(Image.open(BytesIO(out.getvalue())).convert("L"))
    crops = vgsp.plan_crops(out.getvalue(), [])

    assert dark is True
    assert level < 128
    assert len(crops) == 1
    x0, y0, x1, y1 = crops[0]["bbox"]
    assert abs(x0 - 0.25) < 0.06 and abs(y0 - 0.333) < 0.06


def test_plan_crops_finds_a_thin_number_line():
    """A one-pixel axis/number line is a figure, not noise to discard."""
    image = Image.new("RGB", (400, 600), "white")
    draw = ImageDraw.Draw(image)
    draw.line((50, 300, 350, 300), fill=(110, 110, 110), width=1)
    out = BytesIO()
    image.save(out, format="PNG")

    crops = vgsp.plan_crops(out.getvalue(), [])

    assert len(crops) == 1
    x0, y0, x1, y1 = crops[0]["bbox"]
    assert x1 - x0 > 0.6
    assert abs(y0 - 0.5) < 0.06


def test_background_level_detects_a_white_page():
    image = Image.new("RGB", (60, 80), "white")

    level, dark = vgsp._background_level(image)

    assert level > 200
    assert dark is False


def test_crop_bytes_returns_a_jpeg_for_the_box():
    crop = vgsp.crop_bytes(_page_image(), [0.25, 0.33, 0.63, 0.54])

    assert crop.startswith(b"\xff\xd8")  # JPEG SOI marker
    reopened = Image.open(BytesIO(crop))
    assert reopened.size[0] > 10 and reopened.size[1] > 10


def test_parse_description_reads_fenced_json():
    text = """```json
{"kind": "chart", "title": "Growth", "description": "A rising line.",
 "labels": ["2019", "2020"], "confidence": 0.82}
```"""

    parsed = vgsp.parse_description(text)

    assert parsed["kind"] == "chart"
    assert parsed["title"] == "Growth"
    assert parsed["description"] == "A rising line."
    assert parsed["labels"] == ["2019", "2020"]
    assert abs(parsed["confidence"] - 0.82) < 1e-6


def test_parse_description_falls_back_to_prose():
    parsed = vgsp.parse_description("A diagram of two arrows pointing right.")

    assert parsed["kind"] == "other"
    assert parsed["description"] == "A diagram of two arrows pointing right."
    assert parsed["confidence"] == 0.0


def test_parse_description_unknown_kind_becomes_diagram():
    parsed = vgsp.parse_description('{"kind": "weird", "description": "x"}')

    assert parsed["kind"] == "diagram"


def test_attach_figures_places_a_figure_in_reading_order():
    page = PageResult(
        page_no=1,
        markdown="first\n\nsecond",
        source="native",
        blocks=[
            {"kind": "text", "text": "first", "bbox": [0.0, 0.0, 1.0, 0.1]},
            {"kind": "figure", "area": 0.2},
            {"kind": "text", "text": "second", "bbox": [0.0, 0.7, 1.0, 0.8]},
        ],
    )
    crops = [{"bbox": [0.1, 0.4, 0.9, 0.6]}]
    descriptions = [
        {"kind": "diagram", "title": "Arrows", "description": "Two arrows.", "labels": ["a"]}
    ]

    updated = vgsp.attach_figures(page, crops, descriptions)

    kinds = [block.get("kind") for block in updated.blocks]
    # The anonymous native figure is replaced by the described one between the
    # two text runs, not appended at the end.
    assert kinds == ["text", "figure", "text"]
    figure = updated.blocks[1]
    assert figure["caption"] == "Arrows"
    assert figure["source"] == "vgsp"
    assert figure["bbox"] == [0.1, 0.4, 0.9, 0.6]
    assert "> Figure: Arrows" in updated.markdown
    assert updated.source == "vgsp"
    assert updated.flags["vgsp_figures"] == 1


def test_attach_figures_keeps_the_page_when_nothing_was_described():
    page = PageResult(
        page_no=2,
        markdown="body",
        source="native",
        blocks=[{"kind": "text", "text": "body", "bbox": [0.0, 0.0, 1.0, 0.1]}],
    )

    updated = vgsp.attach_figures(page, [{"bbox": [0.1, 0.4, 0.9, 0.6]}], [None])

    assert updated is page


def test_vgsp_pass_rebuilds_markdown_from_described_figures(tmp_path):
    from aiolocal.config import Paths, Settings, SettingsStore
    from aiolocal.db import Database
    from aiolocal.documents import DocumentAnalyzer, DocumentJob, PageExtract

    paths = Paths.create(tmp_path / "data")
    store = SettingsStore(paths)
    settings = Settings()
    store.save(settings)
    analyzer = DocumentAnalyzer(paths, store, Database(tmp_path / "memory.db"))
    image = _page_image()
    analyzer._render_pages = lambda path, first, last, dpi: [image]
    analyzer._vision_crop = lambda settings, model, page_no, crop: {
        "kind": "diagram",
        "title": "Box",
        "description": "A box.",
        "labels": [],
        "confidence": 0.9,
    }
    page = PageResult(
        page_no=1,
        markdown="Body",
        source="native",
        blocks=[{"kind": "text", "text": "Body", "bbox": [0.0, 0.0, 1.0, 0.08]}],
    )
    job = DocumentJob(id="j1", filename="a.pdf", path=str(tmp_path / "a.pdf"), title="A")

    out = analyzer._vgsp_pass(
        settings, job, 1, 1, PageExtract(markdown="Body", pages={1: page})
    )

    assert "> Figure: Box" in out.markdown
    assert out.pages[1].source == "vgsp"
    assert out.pages[1].flags["vgsp_figures"] == 1