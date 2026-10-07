"""Tests for reading the text inside figures (the selectable figure overlay)."""

import json
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw

from manuscribe.pipeline import figure_text
from manuscribe.pipeline.figure_text import (
    _chandra_line_text,
    _choose_text,
    _figure_text_reader,
    _line_boxes,
    _read_figure_text,
)
from manuscribe.pipeline.model import OcrEngine, OcrModel
from manuscribe.pipeline.render import _render_region

_FIXTURES = Path(__file__).parent / "fixtures"
# 31051047 page 6: the PtTRI/PtTRII tree and two bar charts with vertical titles.
_TREE_FIGURE = (_FIXTURES / "31051047.pdf", 6, (0.21, 0.09, 0.81, 0.47))


def _chandra(handler_text: str) -> OcrModel:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": handler_text}, "finish_reason": "stop"}
                ]
            },
        )

    return OcrModel(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        base_url="http://srv/v1",
        model="chandra",
        concurrency=2,
        engine=OcrEngine.CHANDRA,
    )


class TestChandraLineText:
    @pytest.mark.parametrize(
        ("raw", "text"),
        [
            (
                '<div data-bbox="0 0 999 999" data-label="Section-Header">'
                "<h2>Relative expression levels</h2></div>",
                "Relative expression levels",
            ),
            # A crop this small often comes back with no div at all.
            ("<p>pH</p>", "pH"),
            ("<p>NADH, H<sup>+</sup></p>", "NADH, H+"),
            (r"<p><math>\text{SO}_3^-</math></p>", "SO3⁻"),
            ("<p>Mg&lt;2</p>", "Mg<2"),
        ],
    )
    def test_reads_plain_text(self, raw: str, text: str) -> None:
        assert _chandra_line_text(raw) == text

    def test_figure_labelled_answer_is_a_description_not_text(self) -> None:
        raw = (
            '<div data-bbox="0 0 999 999" data-label="Image">'
            "<p>The logo for IsfD, featuring the letters</p></div>"
        )
        assert _chandra_line_text(raw) == ""


class TestChooseText:
    def test_prefers_chandra(self) -> None:
        assert _choose_text(
            "Datura stramonium (DsTRII)", "Datura stramonium(DsTRIl)"
        ) == ("Datura stramonium (DsTRII)")

    def test_falls_back_to_local_when_chandra_is_empty(self) -> None:
        assert _choose_text("", "IslAB") == "IslAB"

    def test_falls_back_to_local_when_chandra_describes(self) -> None:
        assert _choose_text("The logo for IsIAB, featuring", "IslAB") == "IslAB"

    def test_keeps_chandra_when_local_read_nothing(self) -> None:
        assert _choose_text("activity (%)", "") == "activity (%)"


class TestLineDetection:
    def test_finds_horizontal_and_vertical_lines_in_a_real_figure(self) -> None:
        pdf, page, region = _TREE_FIGURE
        image = _render_region(pdf, page, region, 2000)
        boxes = _line_boxes(image)
        # 18 species labels alone; the two rotated axis titles are tall boxes.
        assert len(boxes) >= 30
        assert sum(1 for x0, y0, x1, y1 in boxes if (y1 - y0) > 2 * (x1 - x0)) >= 2
        assert all(0 <= x0 < x1 <= image.width for x0, _, x1, _ in boxes)
        assert all(0 <= y0 < y1 <= image.height for _, y0, _, y1 in boxes)

    def test_blank_image_has_no_lines(self) -> None:
        assert _line_boxes(Image.new("RGB", (200, 100), "white")) == []


class TestReadFigureText:
    def test_lines_are_boxed_as_fractions_and_read_by_chandra(self) -> None:
        image = Image.new("RGB", (600, 200), "white")
        ImageDraw.Draw(image).text(
            (40, 60), "Relative TRII", fill="black", font_size=48
        )
        with _chandra("<p>CHANDRA</p>") as ocr:
            lines = _read_figure_text(image, ocr)
        assert lines
        assert {line.text for line in lines} == {"CHANDRA"}
        for line in lines:
            x0, y0, x1, y1 = line.box
            assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
            assert not line.vertical

    def test_description_answer_falls_back_to_the_local_read(self) -> None:
        image = Image.new("RGB", (600, 200), "white")
        ImageDraw.Draw(image).text((40, 60), "TauF", fill="black", font_size=48)
        description = (
            '<div data-bbox="0 0 999 999" data-label="Image"><p>An oval logo</p></div>'
        )
        with _chandra(description) as ocr:
            lines = _read_figure_text(image, ocr)
        assert [line.text for line in lines] == ["TauF"]


class TestFigureTextReader:
    def test_failure_declines_the_overlay(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def boom(_image: Image.Image, _ocr: OcrModel) -> tuple[()]:
            raise httpx.ConnectError("server gone")

        monkeypatch.setattr(figure_text, "_read_figure_text", boom)
        pdf, page, region = _TREE_FIGURE
        with _chandra("") as ocr:
            read = _figure_text_reader(pdf, ocr, first_page=page - 1)
            assert read(1, region) == ()
        assert "figure text overlay declined for page 6" in caplog.text

    def test_source_page_is_offset_by_first_page(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[int, int]] = []

        def size(image: Image.Image, _ocr: OcrModel) -> tuple[()]:
            seen.append(image.size)
            return ()

        monkeypatch.setattr(figure_text, "_read_figure_text", size)
        pdf, page, region = _TREE_FIGURE
        with _chandra("") as ocr:
            _figure_text_reader(pdf, ocr, first_page=2)(page - 2, region)
        assert seen == [_render_region(pdf, page, region, 2000).size]


def test_payload_survives_json_round_trip() -> None:
    # The attribute payload is plain JSON; a non-ASCII figure label must survive.
    assert json.loads(json.dumps({"t": "Mg²⁺ (mM)"})) == {"t": "Mg²⁺ (mM)"}
