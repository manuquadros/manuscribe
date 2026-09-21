"""Tests for the final document-assembly HTML sanitization boundary.

LightOnOCR transcribes whatever the source PDF's visible text/markup shows, so a
corrupted or crafted PDF can make the model emit ``<script>``/``<iframe>``/an
``on*`` handler that markdown.py's ``html: True`` passthrough would otherwise
carry verbatim into the document HTML the D3 Annotation Hub stores and serves.
``_sanitize_content_html`` (assemble.py) is the final allow-list pass every piece
of OCR-sourced content HTML goes through before reaching the shell.
"""

import html as _html
import re

from helpers import _body, _byline, _fake_image, _header_h1, _run_lighton

from manuscribe.pipeline.assemble import _assemble_document, _sanitize_content_html
from manuscribe.pipeline.text import _strip_img_tags


class TestSanitizeContentHtml:
    """Direct coverage of the allow-list boundary itself — the same function
    assemble.py runs title_html/byline_html/abstract/metadata/body through."""

    def test_script_tag_and_content_stripped(self) -> None:
        assert _sanitize_content_html("<script>alert(1)</script>safe") == "safe"

    def test_inline_event_handler_attribute_stripped(self) -> None:
        html = _sanitize_content_html("Text with <img src=x onerror=alert(1)> inline.")
        assert "onerror" not in html
        assert "alert(1)" not in html
        assert '<img src="x">' in html

    def test_iframe_tag_and_content_stripped(self) -> None:
        html = _sanitize_content_html(
            '<iframe src="https://evil.example"></iframe>after'
        )
        assert "<iframe" not in html
        assert html == "after"

    def test_javascript_scheme_src_stripped(self) -> None:
        html = _sanitize_content_html('<img src="javascript:alert(1)" alt="">')
        assert "javascript:" not in html
        assert "src=" not in html

    def test_title_context_event_handler_stripped(self) -> None:
        html = _sanitize_content_html("Real Title <img src=x onerror=alert(1)>")
        assert "onerror" not in html
        assert "Real Title" in html

    def test_byline_context_script_stripped(self) -> None:
        html = _sanitize_content_html("Jane Doe<sup>1</sup><script>alert(1)</script>")
        assert "<script" not in html
        assert "alert(1)" not in html
        assert "Jane Doe<sup>1</sup>" in html

    def test_table_cell_script_stripped_structure_kept(self) -> None:
        html = _sanitize_content_html(
            '<table><tbody><tr><td colspan="2">'
            "<script>alert(1)</script>Cell <sup>a</sup> text</td></tr></tbody></table>"
        )
        assert "<script" not in html
        assert '<td colspan="2">Cell <sup>a</sup> text</td>' in html

    def test_load_bearing_tags_pass_through(self) -> None:
        html = (
            "<p>Some <em>italic</em> and <strong>bold</strong> prose with "
            "H<sub>2</sub>O and NAD<sup>+</sup>.<br>"
            "A second line.</p>"
        )
        assert _sanitize_content_html(html) == html

    def test_data_uri_figure_image_passes_through(self) -> None:
        html = (
            '<figure><img src="data:image/png;base64,AAAA" alt="">'
            "<figcaption>A caption.</figcaption></figure>"
        )
        assert _sanitize_content_html(html) == html

    def test_anchor_tag_unwrapped(self) -> None:
        # Nothing in manuscribe emits <a>; the block-level markdown-it link rule
        # can still turn OCR prose shaped like a citation adjacency into one, so
        # confirm it is unwrapped (text kept, tag/href dropped) rather than kept.
        html = _sanitize_content_html('<a href="javascript:alert(1)">12</a>')
        assert html == "12"


class TestSanitizeEndToEnd:
    """The seam is actually wired into ``_assemble_document`` (not just present
    as a standalone function) — dangerous markup injected at each content site
    a real OCR page could produce is gone from the assembled document."""

    def test_script_and_event_handler_stripped_from_body(self) -> None:
        img = _fake_image(1190, 1540)
        md = (
            "# T\n\n## Abstract\n\nA.\n\n## Body\n\n"
            "<script>alert(1)</script>\n\n"
            "Text with <img src=x onerror=alert(1)> inline and "
            '<iframe src="javascript:alert(1)"></iframe> more.\n\n'
            '<table><tr><td colspan="2"><script>alert(1)</script>'
            "Cell <sup>a</sup> text</td></tr></table>\n"
        )
        html = _run_lighton([md], image=img)
        assert "<script" not in html
        assert "onerror" not in html
        assert "<iframe" not in html
        assert "alert(1)" not in html
        body = _body(html)
        assert "Text with" in body
        assert '<td colspan="2">Cell <sup>a</sup> text</td>' in body

    def test_script_stripped_from_figure_caption(self) -> None:
        img = _fake_image(1190, 1540)
        md = (
            "# T\n\n## Abstract\n\nA.\n\n## Body\n\n"
            "![image](i.png)100,100,900,600\n\n"
            "Figure 1. <script>alert(1)</script>A real caption with "
            "<sup>a</sup> marker.\n"
        )
        html = _run_lighton([md], image=img)
        assert "<script" not in html
        assert "alert(1)" not in html
        assert (
            "<figcaption>Figure 1. A real caption with <sup>a</sup> marker."
            "</figcaption>" in html
        )

    def test_title_and_byline_event_handler_stripped(self) -> None:
        img = _fake_image(1190, 1540)
        md = (
            "# Real Title <img src=x onerror=alert(1)>\n\n"
            "Jane Doe<sup>1</sup><script>alert(1)</script>\n\n"
            "## Abstract\n\nA.\n\n## Body\n\nSome body text.\n"
        )
        html = _run_lighton([md], image=img)
        assert "onerror" not in html
        assert "<script" not in html
        assert "alert(1)" not in html
        assert "Real Title" in _header_h1(html)
        assert "Jane Doe" in _byline(html)


class TestDocumentTitleEscaping:
    """The browser-tab <title>, the <h1> and the plain-text title a consumer stores
    are three views of one string; only the <h1> keeps markup."""

    def test_ampersand_title_spelled_once_across_the_three_views(self) -> None:
        md = (
            "# Tea & Coffee *Biosynthesis*\n\n"
            "Jane Doe\n\n## Abstract\n\nA.\n\n## Body\n\nSome body text.\n"
        )
        html, title, _ = _assemble_document([md], [_fake_image(1190, 1540)])

        assert title == "Tea & Coffee Biosynthesis"
        tab = re.search(r"<title>(.*?)</title>", html)
        assert tab, "<title> not found"
        assert tab.group(1) == "Tea &amp; Coffee Biosynthesis"
        assert _html.unescape(tab.group(1)) == title
        assert _header_h1(html) == "Tea &amp; Coffee <em>Biosynthesis</em>"


class TestUntrustedImageSrc:
    """The ``<img src>`` trust boundary: a transcribed image element is dropped
    before the pipeline adds its own, so the final allow-list pass can keep
    accepting whatever src the caller's ``ImageSink`` returned."""

    _PREAMBLE = "# T\n\nJane Doe\n\n## Abstract\n\nA.\n\n## Body\n\n"

    def test_markdown_image_external_src_dropped_from_body(self) -> None:
        html = _run_lighton(
            [self._PREAMBLE + "Prose ![x](http://attacker.example/track.png) more.\n"]
        )
        assert "attacker.example" not in html
        assert "<img" not in _body(html)
        assert "Prose" in _body(html)

    def test_raw_img_tag_external_src_dropped_from_body(self) -> None:
        html = _run_lighton(
            [
                self._PREAMBLE
                + '<p>Prose <img src="http://attacker.example/track.png"> more.</p>\n'
            ]
        )
        assert "attacker.example" not in html
        assert "<img" not in _body(html)

    def test_raw_img_tag_external_src_dropped_from_figure_caption(self) -> None:
        img = _fake_image(1190, 1540)
        md = (
            self._PREAMBLE + "![image](i.png)100,100,900,600\n\n"
            'Figure 1. A caption <img src="http://attacker.example/t.png"> here.\n'
        )
        html = _run_lighton([md], image=img)
        assert "attacker.example" not in html
        caption = re.search(r"<figcaption>(.*?)</figcaption>", html, re.DOTALL)
        assert caption is not None
        assert "<img" not in caption.group(1)

    def test_uppercase_and_respliced_img_tags_are_stripped(self) -> None:
        # An HTML parser reads either spelling as an image: <IMG> because tag names
        # are case-insensitive, and the second because removing the inner tag in a
        # single pass splices a fresh one out of the text around it.
        assert _strip_img_tags('a<IMG SRC="http://e/x.png">b') == "ab"
        assert _strip_img_tags('<im<img x>g src="http://e/x.png">') == ""

    def test_pipeline_figure_keeps_its_data_uri(self) -> None:
        img = _fake_image(1190, 1540)
        md = self._PREAMBLE + "![image](i.png)100,100,900,600\n\nFigure 1. A caption.\n"
        html = _run_lighton([md], image=img)
        assert '<figure><img src="data:image/png;base64,' in html

    def test_sink_returned_external_url_survives(self) -> None:
        img = _fake_image(1190, 1540)
        md = self._PREAMBLE + "![image](i.png)100,100,900,600\n\nFigure 1. A caption.\n"
        html, _, _ = _assemble_document(
            [md], [img], None, lambda _b, _m: "https://cdn.example/store/fig1.png"
        )
        assert '<img src="https://cdn.example/store/fig1.png"' in html


class TestOcrDocumentPagesProgress:
    """``_ocr_document_pages`` reports progress against the document's full page
    count, with any leading skipped pages already counted done — see
    ``on_page_done`` on :func:`lightonocr_pdf_to_document`."""

    def test_reports_skip_offset_then_climbs_to_total(self, monkeypatch) -> None:
        from unittest.mock import MagicMock

        import httpx

        from manuscribe.pipeline.assemble import _ocr_document_pages
        from manuscribe.pipeline.layers import _DocumentLayers
        from manuscribe.pipeline.model import OcrModel

        # Two leading pages are skipped by the (real, unmocked) skip detector;
        # what matters here is only that _ocr_document_pages reports the skip
        # against the full page count, so the detector itself is stubbed out.
        monkeypatch.setattr(
            "manuscribe.pipeline.assemble._leading_image_only_pages",
            lambda layers: 2,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "ok"}}]}
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        ocr = OcrModel(client=client, base_url="http://srv/v1", model="lightonocr")
        images = [_fake_image(8, 8) for _ in range(5)]
        calls: list[tuple[int, int]] = []

        result = _ocr_document_pages(
            images,
            MagicMock(spec=_DocumentLayers),
            ocr,
            on_page_done=lambda done, total: calls.append((done, total)),
        )

        assert result == ["", "", "ok", "ok", "ok"]
        # First call reports the 2 skipped pages as already done, before any OCR
        # request goes out; the 3 OCR'd pages then climb from there to the PDF's
        # full page count of 5 — never the post-skip subset (3).
        assert calls[0] == (2, 5)
        assert sorted(calls[1:]) == [(3, 5), (4, 5), (5, 5)]

    def test_no_callback_when_none(self, monkeypatch) -> None:
        from unittest.mock import MagicMock

        import httpx

        from manuscribe.pipeline.assemble import _ocr_document_pages
        from manuscribe.pipeline.layers import _DocumentLayers
        from manuscribe.pipeline.model import OcrModel

        monkeypatch.setattr(
            "manuscribe.pipeline.assemble._leading_image_only_pages",
            lambda layers: 0,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "ok"}}]}
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        ocr = OcrModel(client=client, base_url="http://srv/v1", model="lightonocr")
        images = [_fake_image(8, 8), _fake_image(9, 8)]
        result = _ocr_document_pages(images, MagicMock(spec=_DocumentLayers), ocr)
        assert result == ["ok", "ok"]
