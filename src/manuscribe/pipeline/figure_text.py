"""Text inside figures, for a selectable overlay on the figure crop.

The figure region is re-rendered from the PDF at high resolution.  RapidOCR's
PP-OCR text-line detector (local, CPU, bundled models) supplies the line boxes,
since no engine served by vLLM reports text positions.  chandra-ocr-2 reads each
line from its own crop.  RapidOCR's recognizer is the fallback where chandra answers
with a description instead of the text.  Why the work is split this way is
``docs/design.rst`` § "Figure text: geometry from a detector, words from the reader
that reads best".
"""

from __future__ import annotations

import functools
import html as _html
import logging
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path  # noqa: TC003 — beartype reads annotations at runtime

import numpy as np
from PIL import Image  # noqa: TC002 — beartype reads annotations at runtime
from rapidocr import RapidOCR
from rapidocr.ch_ppocr_det.utils import TextDetOutput
from rapidocr.ch_ppocr_rec.typings import TextRecOutput
from rapidocr.utils.output import RapidOCROutput

from manuscribe.pipeline.block import _FIGURE_LABELS
from manuscribe.pipeline.chandra import _iter_divs
from manuscribe.pipeline.figures import FigureTextLine, FigureTextReader
from manuscribe.pipeline.latex import _latex_to_html
from manuscribe.pipeline.model import OcrModel, _ocr_line
from manuscribe.pipeline.render import _render_region
from manuscribe.pipeline.text import _visible_text

_log = logging.getLogger(__name__)

_RENDER_LONG_SIDE = 2000
# Room around a detected box so the reader sees whole glyphs, not clipped ones.
_LINE_PAD_PX = 6
_LINE_MAX_NEW_TOKENS = 64
# A box this much taller than wide is a line set bottom-to-top (an axis title).
_VERTICAL_ASPECT = 2
# chandra reads a label on a coloured shape as an image and describes it ("The logo
# for IsfD, featuring…").  A read this much longer than the local recognizer's is
# that description, not the label.
_DESCRIPTION_LENGTH_RATIO = 2
_DESCRIPTION_LENGTH_SLACK = 8
_MATH_RE = re.compile(r"<math[^>]*>(.*?)</math>", re.DOTALL)


@functools.cache
def _engine() -> RapidOCR:
    # onnxruntime uploads usage telemetry to Microsoft from the moment its native
    # library loads, so `disable_telemetry_events()` comes too late; only this
    # variable, read at load, stops it.  RapidOCR imports onnxruntime lazily, on
    # construction, so setting it here precedes the load.  A caller's own value wins.
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    return RapidOCR()


def _line_boxes(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Axis-aligned pixel boxes of the text lines RapidOCR detects in ``image``."""
    result = _engine()(np.asarray(image), use_det=True, use_cls=False, use_rec=False)
    # An image with nothing detected comes back as the empty pipeline output.
    if not isinstance(result, (TextDetOutput, RapidOCROutput)):
        raise TypeError(f"RapidOCR detection returned {type(result).__name__}")
    if result.boxes is None:
        return []
    return [
        (
            max(math.floor(min(x for x, _ in quad)), 0),
            max(math.floor(min(y for _, y in quad)), 0),
            min(math.ceil(max(x for x, _ in quad)), image.width),
            min(math.ceil(max(y for _, y in quad)), image.height),
        )
        for quad in result.boxes
    ]


def _line_crop(
    image: Image.Image, box: tuple[int, int, int, int], vertical: bool
) -> Image.Image:
    x0, y0, x1, y1 = box
    crop = image.crop(
        (
            max(x0 - _LINE_PAD_PX, 0),
            max(y0 - _LINE_PAD_PX, 0),
            min(x1 + _LINE_PAD_PX, image.width),
            min(y1 + _LINE_PAD_PX, image.height),
        )
    )
    # A vertical figure line reads bottom-to-top; a quarter turn clockwise sets it
    # upright for readers that only read horizontal text.
    return crop.rotate(-90, expand=True) if vertical else crop


def _local_text(crop: Image.Image) -> str:
    result = _engine()(np.asarray(crop), use_det=False, use_cls=False, use_rec=True)
    if not isinstance(result, (TextRecOutput, RapidOCROutput)):
        raise TypeError(f"RapidOCR recognition returned {type(result).__name__}")
    return " ".join(result.txts or ()).strip()


def _chandra_line_text(raw: str) -> str:
    """The plain text of chandra's answer for one line crop.

    The answer is the div sequence of a page, or — for a crop this small, often —
    a bare element with no div at all; both are accepted.  A figure-labelled div is
    chandra describing the crop rather than transcribing it, and yields ``""``."""
    if "<div" in raw:
        divs = _iter_divs(raw)
        if any(d.label in _FIGURE_LABELS for d in divs):
            return ""
        inner = " ".join(d.inner_html for d in divs)
    else:
        inner = raw
    inner = _MATH_RE.sub(lambda m: f"${m.group(1)}$", inner)
    return " ".join(_html.unescape(_visible_text(_latex_to_html(inner))).split())


def _choose_text(chandra: str, local: str) -> str:
    """chandra's reading of a line, unless it is missing or a description."""
    if not chandra:
        return local
    if local and len(chandra) > (
        _DESCRIPTION_LENGTH_RATIO * len(local) + _DESCRIPTION_LENGTH_SLACK
    ):
        return local
    return chandra


def _read_figure_text(image: Image.Image, ocr: OcrModel) -> tuple[FigureTextLine, ...]:
    """The text lines inside a figure image, boxed as fractions of it."""
    boxes = _line_boxes(image)
    vertical = [(y1 - y0) > _VERTICAL_ASPECT * (x1 - x0) for x0, y0, x1, y1 in boxes]
    crops = [_line_crop(image, b, v) for b, v in zip(boxes, vertical, strict=True)]
    with ThreadPoolExecutor(max_workers=ocr.concurrency) as pool:
        remote = pool.map(
            lambda crop: _ocr_line(crop, ocr, _LINE_MAX_NEW_TOKENS), crops
        )
        # The local recognizer runs here while the remote reads are in flight.
        local = [_local_text(crop) for crop in crops]
        chandra = [_chandra_line_text(raw) for raw in remote]
    width, height = image.size
    lines: list[FigureTextLine] = []
    for (x0, y0, x1, y1), is_vertical, remote_text, local_text in zip(
        boxes, vertical, chandra, local, strict=True
    ):
        text = _choose_text(remote_text, local_text)
        if text:
            lines.append(
                FigureTextLine(
                    text,
                    (x0 / width, y0 / height, x1 / width, y1 / height),
                    is_vertical,
                )
            )
    return tuple(lines)


def _figure_text_reader(
    pdf_path: Path, ocr: OcrModel, first_page: int
) -> FigureTextReader:
    """A ``FigureTextReader`` (``pipeline.figures``) over ``pdf_path``,
    whose ``source_page`` 0 is PDF page ``first_page``."""

    def read(
        source_page: int, region: tuple[float, float, float, float]
    ) -> tuple[FigureTextLine, ...]:
        try:
            image = _render_region(
                pdf_path, first_page + source_page, region, _RENDER_LONG_SIDE
            )
            return _read_figure_text(image, ocr)
        except Exception:
            # Broad on purpose: the overlay is an addition to a figure that is
            # already cropped and placed, so any failure here (the OCR server, the
            # local detector, the render) declines this figure's overlay instead of
            # aborting the document.
            _log.warning(
                "figure text overlay declined for page %d region %r",
                first_page + source_page,
                region,
                exc_info=True,
            )
            return ()

    return read
