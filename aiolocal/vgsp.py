"""VGSP: visual-grounded structured parsing (delta-vision crop -> VLM).

Opt-in. The native parser gives exact text runs with bounding boxes; this module
uses that ground truth to avoid re-reading a page it already understands.

Per page:

1. Every text, heading, question, table and equation block marks a region that is
   already covered, so no model ever re-transcribes it.
2. The page raster is downscaled and thresholded. Content that survives outside
   the covered regions is a candidate figure, chart or diagram.
3. Only those surviving regions are cropped and described by the vision model.
4. Each description comes back as a ``figure`` block at the crop's bbox, so
   reading order and per-block provenance survive.

The geometry step costs one raster and no model call, which is the whole point:
a text-only page never reaches the model.
"""

from __future__ import annotations

import json
import re
from io import BytesIO

from .extract import PageResult, render_markdown

# Kinds whose bbox is already carried by the text layer.
COVERED_KINDS = ("text", "heading", "question", "table", "equation")
DESCRIBED_KINDS = ("chart", "diagram", "photo", "table-fragment", "figure", "other")


def _bbox(block: dict) -> tuple[float, float, float, float] | None:
    box = block.get("bbox")
    if not (isinstance(box, (list, tuple)) and len(box) == 4):
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in box)
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return (
        max(0.0, min(1.0, x0)),
        max(0.0, min(1.0, y0)),
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
    )


def covered_boxes(blocks: list[dict]) -> list[tuple[float, float, float, float]]:
    """Normalised regions of a page already carried by the text layer."""
    boxes: list[tuple[float, float, float, float]] = []
    for block in blocks or []:
        if str(block.get("kind") or "") not in COVERED_KINDS:
            continue
        box = _bbox(block)
        if box is not None:
            boxes.append(box)
    return boxes


def _cell_bbox(cells: list[tuple[int, int]], grid_w: int, grid_h: int) -> tuple[float, float, float, float]:
    xs = [cell[0] for cell in cells]
    ys = [cell[1] for cell in cells]
    return (
        min(xs) / grid_w,
        min(ys) / grid_h,
        (max(xs) + 1) / grid_w,
        (max(ys) + 1) / grid_h,
    )


def _components(free: list[list[bool]], grid_w: int, grid_h: int) -> list[list[tuple[int, int]]]:
    """8-connected components of free cells."""
    seen = [[False] * grid_w for _ in range(grid_h)]
    components: list[list[tuple[int, int]]] = []
    for sy in range(grid_h):
        for sx in range(grid_w):
            if not free[sy][sx] or seen[sy][sx]:
                continue
            stack = [(sx, sy)]
            seen[sy][sx] = True
            cells: list[tuple[int, int]] = []
            while stack:
                x, y = stack.pop()
                cells.append((x, y))
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if ny < 0 or ny >= grid_h:
                        continue
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = x + dx
                        if nx < 0 or nx >= grid_w:
                            continue
                        if free[ny][nx] and not seen[ny][nx]:
                            seen[ny][nx] = True
                            stack.append((nx, ny))
            components.append(cells)
    return components


def _background_level(picture) -> tuple[int, bool]:
    """Estimate a page's background luminance and polarity.

    The page margin is the most reliable background sample: it is not covered
    by text or a figure. Sampling the border also works for dark-mode papers
    (white text on a dark ground) and for a page whose centre is one large
    picture. ``dark`` is True when the background is darker than mid-grey, so
    content must be detected as *lighter* pixels.
    """
    width, height = picture.size
    if picture.mode != "L":
        picture = picture.convert("L")
    pixels = picture.load()
    samples: list[int] = []
    step = max(1, min(width, height) // 120)
    for x in range(0, width, step):
        samples.append(pixels[x, 0])
        samples.append(pixels[x, height - 1])
    for y in range(0, height, step):
        samples.append(pixels[0, y])
        samples.append(pixels[width - 1, y])
    if not samples:
        return 255, False
    samples.sort()
    level = samples[len(samples) // 2]
    return int(level), level < 128


def _merge_boxes(
    boxes: list[tuple[float, float, float, float]], gap: float = 0.008
) -> list[tuple[float, float, float, float]]:
    """Merge touching boxes so a dashed line or axis becomes one figure."""
    pending = list(boxes)
    changed = True
    while changed:
        changed = False
        merged: list[tuple[float, float, float, float]] = []
        while pending:
            a = pending.pop()
            index = 0
            while index < len(pending):
                b = pending[index]
                if (
                    a[0] - gap <= b[2]
                    and b[0] - gap <= a[2]
                    and a[1] - gap <= b[3]
                    and b[1] - gap <= a[3]
                ):
                    a = (
                        min(a[0], b[0]),
                        min(a[1], b[1]),
                        max(a[2], b[2]),
                        max(a[3], b[3]),
                    )
                    pending.pop(index)
                    changed = True
                else:
                    index += 1
            merged.append(a)
        pending = merged
    return pending


def plan_crops(
    image: bytes,
    blocks: list[dict],
    *,
    grid: int = 160,
    threshold: int | None = None,
    min_area: float = 0.0004,
    min_width: float = 0.02,
    min_height: float = 0.006,
    pad: float = 0.01,
) -> list[dict]:
    """Find figure regions that the text layer does not already cover.

    The page background is measured first. A white page, a dark-mode page and a
    tinted page then share one rule: content is whatever differs from the
    background by a real margin. The old fixed ``< 245`` test only worked on
    white paper and missed every shape drawn on a dark or coloured ground.

    Returns ``[{"bbox": [x0, y0, x1, y1]}, ...]`` in reading order (top to
    bottom, then left to right). Nothing is cropped here, so the decision is
    cheap and testable without a vision model.
    """
    try:
        from PIL import Image, ImageFilter
    except Exception:
        return []
    try:
        picture = Image.open(BytesIO(image)).convert("L")
    except Exception:
        return []
    width, height = picture.size
    if width <= 0 or height <= 0:
        return []
    background, dark = _background_level(picture)
    grid_w = max(40, int(grid))
    grid_h = max(30, int(round(height * grid_w / width)))
    thumb = picture.resize((grid_w, grid_h))
    # Preserve hairlines: a 1-pixel axis or number line can vanish when the
    # raster is downscaled. Dilating the content colour before thresholding
    # keeps it, and text regions are masked out anyway.
    try:
        thumb = thumb.filter(ImageFilter.MaxFilter(3) if dark else ImageFilter.MinFilter(3))
    except Exception:
        pass
    pixels = thumb.load()

    # 1. Covered cells from the text layer.
    covered = [[False] * grid_w for _ in range(grid_h)]
    for x0, y0, x1, y1 in covered_boxes(blocks):
        left = max(0, int(x0 * grid_w))
        right = min(grid_w - 1, int(x1 * grid_w))
        top = max(0, int(y0 * grid_h))
        bottom = min(grid_h - 1, int(y1 * grid_h))
        for y in range(top, bottom + 1):
            row = covered[y]
            for x in range(left, right + 1):
                row[x] = True

    # 2. Content that survives outside the covered regions. The margin is
    # relative to the measured background, with a floor so paper texture and
    # JPEG noise never count as ink.
    span = (255 - background) if dark else background
    margin = max(14, int(round(0.10 * span)))
    cutoff = background + margin if dark else background - margin
    if threshold is not None:
        # Explicit override kept for callers that already know the page type.
        if dark:
            content = lambda value: value > int(threshold)
        else:
            content = lambda value: value < int(threshold)
    elif dark:
        content = lambda value: value > cutoff
    else:
        content = lambda value: value < cutoff
    free = [
        [content(pixels[x, y]) and not covered[y][x] for x in range(grid_w)]
        for y in range(grid_h)
    ]

    # 3. Components, merged so a dashed line or an axis with ticks is one crop.
    total = grid_w * grid_h
    raw: list[tuple[float, float, float, float]] = []
    for cells in _components(free, grid_w, grid_h):
        if len(cells) < max(1, int(min_area * total)):
            continue
        raw.append(_cell_bbox(cells, grid_w, grid_h))
    crops: list[dict] = []
    for x0, y0, x1, y1 in _merge_boxes(raw):
        if (x1 - x0) < min_width or (y1 - y0) < min_height:
            continue
        crops.append(
            {
                "bbox": [
                    round(max(0.0, x0 - pad), 4),
                    round(max(0.0, y0 - pad), 4),
                    round(min(1.0, x1 + pad), 4),
                    round(min(1.0, y1 + pad), 4),
                ]
            }
        )
    crops.sort(key=lambda crop: (crop["bbox"][1], crop["bbox"][0]))
    return crops


def crop_bytes(image: bytes, box: list[float]) -> bytes:
    """The JPEG bytes of one normalised bbox. Empty on failure."""
    try:
        from PIL import Image
    except Exception:
        return b""
    try:
        picture = Image.open(BytesIO(image)).convert("RGB")
    except Exception:
        return b""
    width, height = picture.size
    left = max(0, int(box[0] * width))
    top = max(0, int(box[1] * height))
    right = min(width, int(box[2] * width))
    bottom = min(height, int(box[3] * height))
    if right <= left or bottom <= top:
        return b""
    out = BytesIO()
    picture.crop((left, top, right, bottom)).save(out, format="JPEG", quality=85)
    return out.getvalue()


def parse_description(text: str) -> dict:
    """Read the VLM's JSON answer, tolerating a code fence or plain prose."""
    raw = (text or "").strip()
    if not raw:
        return {}
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S | re.I)
    candidate = fenced.group(1).strip() if fenced else raw
    start = candidate.find("{")
    end = candidate.rfind("}")
    payload: dict = {}
    if start >= 0 and end > start:
        try:
            parsed = json.loads(candidate[start : end + 1])
            if isinstance(parsed, dict):
                payload = parsed
        except (TypeError, ValueError):
            payload = {}
    kind = str(payload.get("kind") or "").strip().lower()
    if kind not in DESCRIBED_KINDS:
        kind = "diagram" if payload else "other"
    labels = payload.get("labels") or payload.get("extracted_labels") or []
    if isinstance(labels, str):
        labels = [part.strip() for part in labels.split(",") if part.strip()]
    if not isinstance(labels, list):
        labels = []
    try:
        confidence = float(payload.get("confidence"))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "kind": kind,
        "title": str(payload.get("title") or "").strip(),
        "description": str(payload.get("description") or "").strip() or (raw if not payload else ""),
        "labels": [str(label)[:120] for label in labels][:40],
        "confidence": max(0.0, min(1.0, confidence)),
    }


def _figure_block(crop: dict, description: dict, page_no: int) -> dict | None:
    if not description:
        return None
    title = str(description.get("title") or "").strip()
    body = str(description.get("description") or "").strip()
    caption = title or body
    if not caption:
        return None
    return {
        "kind": "figure",
        "page_no": page_no,
        "bbox": list(crop.get("bbox") or []),
        "caption": caption,
        "description": body,
        "labels": list(description.get("labels") or []),
        "confidence": float(description.get("confidence") or 0.0),
        "figure_kind": str(description.get("kind") or "diagram"),
        "source": "vgsp",
    }


def _insert_by_reading_order(blocks: list[dict], figures: list[dict]) -> list[dict]:
    result = list(blocks)
    for figure in figures:
        y = figure["bbox"][1]
        position = len(result)
        for index, block in enumerate(result):
            box = block.get("bbox")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                try:
                    if float(box[1]) > y:
                        position = index
                        break
                except (TypeError, ValueError):
                    continue
        result.insert(position, figure)
    return result


def attach_figures(
    page: PageResult, crops: list[dict], descriptions: list[dict | None]
) -> PageResult:
    """Place crop descriptions into the page as figure blocks.

    Anonymous native figure blocks (a vector drawing with no bbox) are dropped
    once a VGSP description exists for that page: keeping both would say the same
    thing twice.
    """
    figures = []
    for crop, description in zip(crops, descriptions):
        block = _figure_block(crop, description or {}, page.page_no)
        if block is not None:
            figures.append(block)
    if not figures:
        return page
    base = [
        block
        for block in page.blocks
        if not (str(block.get("kind") or "") == "figure" and _bbox(block) is None)
    ]
    blocks = _insert_by_reading_order(base, figures)
    flags = dict(page.flags or {})
    flags["vgsp_figures"] = sum(1 for block in blocks if block.get("source") == "vgsp")
    return PageResult(
        page_no=page.page_no,
        markdown=render_markdown(blocks),
        source="vgsp",
        blocks=blocks,
        flags=flags,
    )