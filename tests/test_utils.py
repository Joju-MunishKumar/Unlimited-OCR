"""Unit tests for shared utilities."""

import json
from unittest.mock import MagicMock, patch

import pytest

import requests

from utils import (
    build_content,
    collect_stream,
    encode_image,
    pdf_to_images,
    retry_request,
    server_ready,
)


class TestEncodeImage:
    def test_jpeg_mime(self, tmp_path):
        img = tmp_path / "test.jpg"
        img.write_bytes(b"\xff\xd8\xff\xe0fake jpeg data")
        result = encode_image(str(img))
        assert result["type"] == "image_url"
        assert result["image_url"]["url"].startswith("data:image/jpeg;base64,")

    def test_png_mime(self, tmp_path):
        img = tmp_path / "test.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\nfake png data")
        result = encode_image(str(img))
        assert result["image_url"]["url"].startswith("data:image/png;base64,")

    def test_webp_mime(self, tmp_path):
        img = tmp_path / "test.webp"
        img.write_bytes(b"RIFF\x00\x00\x00\x00WEBP")
        result = encode_image(str(img))
        assert result["image_url"]["url"].startswith("data:image/webp;base64,")


class TestBuildContent:
    def test_single_image_path(self, tmp_path):
        img = tmp_path / "test.png"
        img.write_bytes(b"fake")
        result = build_content("parse this", str(img))
        assert len(result) == 2
        assert result[0] == {"type": "text", "text": "parse this"}
        assert result[1]["type"] == "image_url"

    def test_multiple_image_paths(self, tmp_path):
        imgs = []
        for i in range(3):
            img = tmp_path / f"test_{i}.png"
            img.write_bytes(b"fake")
            imgs.append(str(img))
        result = build_content("multi page", imgs)
        assert len(result) == 4
        assert result[0]["type"] == "text"
        for item in result[1:]:
            assert item["type"] == "image_url"


class TestCollectStream:
    def _make_response(self, chunks):
        """Create a mock streaming response with given text chunks."""
        lines = []
        for chunk in chunks:
            event = {"choices": [{"delta": {"content": chunk}}]}
            lines.append(f"data:{json.dumps(event)}".encode())
        lines.append(b"data:[DONE]")
        mock_resp = MagicMock()
        mock_resp.iter_lines.return_value = iter(lines)
        return mock_resp

    def test_basic_stream(self):
        resp = self._make_response(["Hello", " ", "World"])
        result = collect_stream(resp)
        assert result["text"] == "Hello World"
        assert result["tokens"] == 3

    def test_empty_stream(self):
        mock_resp = MagicMock()
        mock_resp.iter_lines.return_value = iter([b"data:[DONE]"])
        result = collect_stream(mock_resp)
        assert result["text"] == ""
        assert result["tokens"] == 0
        assert result["decode_time"] == 0

    def test_output_file(self, tmp_path):
        resp = self._make_response(["foo", "bar"])
        out = str(tmp_path / "output.txt")
        result = collect_stream(resp, output_file=out)
        assert result["text"] == "foobar"
        with open(out) as f:
            assert f.read() == "foobar"

    def test_verbose_mode(self, capsys):
        resp = self._make_response(["hi", "!"])
        collect_stream(resp, verbose=True)
        captured = capsys.readouterr()
        assert "hi!" in captured.out

    def test_skips_malformed_json(self):
        mock_resp = MagicMock()
        mock_resp.iter_lines.return_value = iter(
            [
                b"data:not-json",
                b'data:{"choices":[{"delta":{"content":"ok"}}]}',
                b"data:[DONE]",
            ]
        )
        result = collect_stream(mock_resp)
        assert result["text"] == "ok"
        assert result["tokens"] == 1


class TestServerReady:
    @patch("utils.requests.get")
    def test_healthy(self, mock_get):
        mock_get.return_value = MagicMock(status_code=200)
        assert server_ready("http://localhost:10000") is True

    @patch("utils.requests.get")
    def test_unhealthy(self, mock_get):
        mock_get.return_value = MagicMock(status_code=503)
        assert server_ready("http://localhost:10000") is False

    @patch(
        "utils.requests.get",
        side_effect=requests.RequestException("connection refused"),
    )
    def test_connection_error(self, mock_get):
        assert server_ready("http://localhost:10000") is False


class TestRetryRequest:
    def test_success_first_try(self):
        result = retry_request(lambda attempt: "ok", max_retries=3)
        assert result == "ok"

    def test_retries_on_generic_exception(self):
        call_count = {"n": 0}

        def fn(attempt):
            call_count["n"] += 1
            if attempt < 2:
                raise ValueError("transient")
            return "recovered"

        result = retry_request(fn, max_retries=3, backoff_factor=0)
        assert result == "recovered"
        assert call_count["n"] == 3

    def test_raises_after_max_retries(self):
        def fn(attempt):
            raise RuntimeError("always fails")

        with pytest.raises(RuntimeError, match="always fails"):
            retry_request(fn, max_retries=2, backoff_factor=0)


class TestPdfToImages:
    def test_converts_pages(self):
        mock_fitz = MagicMock()
        mock_page1 = MagicMock()
        mock_page2 = MagicMock()
        mock_doc = MagicMock()
        mock_doc.__iter__ = MagicMock(return_value=iter([mock_page1, mock_page2]))
        mock_fitz.open.return_value = mock_doc
        mock_fitz.Matrix.return_value = "matrix"

        with (
            patch.dict("sys.modules", {"fitz": mock_fitz}),
            patch("tempfile.mkdtemp", return_value="/tmp/pdf_ocr_test"),
        ):
            paths = pdf_to_images("/fake/doc.pdf", dpi=150)

        assert len(paths) == 2
        assert paths[0] == "/tmp/pdf_ocr_test/page_0001.png"
        assert paths[1] == "/tmp/pdf_ocr_test/page_0002.png"
        mock_page1.get_pixmap.assert_called_once_with(matrix="matrix")
        mock_page2.get_pixmap.assert_called_once_with(matrix="matrix")
