"""Unit tests for infer.py – covers utility helpers, server management,
streaming collection, job building, CLI parsing, and the top-level run/main
orchestrators.
"""

import argparse
import base64
import io
import json
import os
import subprocess
import tempfile
import time
from types import SimpleNamespace
from unittest import mock

import pytest
import requests

import infer


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def tiny_png(tmp_path):
    """Create a minimal valid 1×1 red PNG file."""
    from struct import pack
    import zlib

    def _make_chunk(chunk_type, data):
        c = chunk_type + data
        return pack(">I", len(data)) + c + pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _make_chunk(b"IHDR", pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    raw_row = b"\x00\xff\x00\x00"  # filter-none + R G B
    idat = _make_chunk(b"IDAT", zlib.compress(raw_row))
    iend = _make_chunk(b"IEND", b"")

    path = tmp_path / "test.png"
    path.write_bytes(sig + ihdr + idat + iend)
    return str(path)


@pytest.fixture()
def tiny_jpg(tmp_path):
    """Create a tiny JPEG file (just enough bytes for the test)."""
    path = tmp_path / "test.jpg"
    path.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 20 + b"\xff\xd9")
    return str(path)


@pytest.fixture()
def image_dir(tmp_path):
    """Directory tree with mixed image and non-image files."""
    (tmp_path / "a.png").write_bytes(b"x" * 100)
    (tmp_path / "b.jpg").write_bytes(b"x" * 200)
    (tmp_path / "c.jpeg").write_bytes(b"x" * 50)
    (tmp_path / "d.bmp").write_bytes(b"x" * 150)
    (tmp_path / "e.webp").write_bytes(b"x" * 80)
    (tmp_path / "readme.txt").write_bytes(b"ignore")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "f.png").write_bytes(b"x" * 300)
    return str(tmp_path)


@pytest.fixture()
def default_args():
    """Return a namespace mimicking parse_args() defaults."""
    return argparse.Namespace(
        image_dir="",
        pdf="",
        output_dir="./outputs",
        concurrency=8,
        gpu="0",
        model_dir="baidu/Unlimited-OCR",
        image_mode="gundam",
        server_log="./log/sglang_server.log",
    )


# ── encode_image ─────────────────────────────────────────────────────────────


class TestEncodeImage:
    def test_png_mime(self, tiny_png):
        result = infer.encode_image(tiny_png)
        assert result["type"] == "image_url"
        url = result["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")

    def test_jpg_mime(self, tiny_jpg):
        result = infer.encode_image(tiny_jpg)
        url = result["image_url"]["url"]
        assert url.startswith("data:image/jpeg;base64,")

    def test_jpeg_mime(self, tmp_path):
        p = tmp_path / "photo.jpeg"
        p.write_bytes(b"\xff\xd8\xff")
        result = infer.encode_image(str(p))
        assert "image/jpeg" in result["image_url"]["url"]

    def test_bmp_mime(self, tmp_path):
        p = tmp_path / "img.bmp"
        p.write_bytes(b"BM" + b"\x00" * 10)
        result = infer.encode_image(str(p))
        assert "image/bmp" in result["image_url"]["url"]

    def test_base64_roundtrip(self, tiny_png):
        with open(tiny_png, "rb") as f:
            raw = f.read()
        result = infer.encode_image(tiny_png)
        encoded_part = result["image_url"]["url"].split(",", 1)[1]
        assert base64.b64decode(encoded_part) == raw


# ── build_content ────────────────────────────────────────────────────────────


class TestBuildContent:
    def test_structure(self, tiny_png):
        content = infer.build_content(tiny_png)
        assert len(content) == 2
        assert content[0] == {"type": "text", "text": infer.PROMPT}
        assert content[1]["type"] == "image_url"

    def test_uses_encode_image(self, tiny_png):
        content = infer.build_content(tiny_png)
        expected = infer.encode_image(tiny_png)
        assert content[1] == expected


# ── collect_dataset_images ───────────────────────────────────────────────────


class TestCollectDatasetImages:
    def test_finds_all_images(self, image_dir):
        images = infer.collect_dataset_images(image_dir)
        basenames = [os.path.basename(p) for p in images]
        for name in ("a.png", "b.jpg", "c.jpeg", "d.bmp", "e.webp", "f.png"):
            assert name in basenames

    def test_excludes_non_images(self, image_dir):
        images = infer.collect_dataset_images(image_dir)
        basenames = [os.path.basename(p) for p in images]
        assert "readme.txt" not in basenames

    def test_sorted_descending_by_size(self, image_dir):
        images = infer.collect_dataset_images(image_dir)
        sizes = [os.path.getsize(p) for p in images]
        assert sizes == sorted(sizes, reverse=True)

    def test_empty_dir(self, tmp_path):
        assert infer.collect_dataset_images(str(tmp_path)) == []

    def test_recursive_into_subdirs(self, image_dir):
        images = infer.collect_dataset_images(image_dir)
        sub_images = [p for p in images if os.path.join("sub", "f.png") in p]
        assert len(sub_images) == 1


# ── server_ready ─────────────────────────────────────────────────────────────


class TestServerReady:
    def test_returns_true_on_200(self):
        mock_resp = mock.Mock()
        mock_resp.status_code = 200
        with mock.patch("infer.requests.get", return_value=mock_resp):
            assert infer.server_ready("http://localhost:10000") is True

    def test_returns_false_on_non_200(self):
        mock_resp = mock.Mock()
        mock_resp.status_code = 503
        with mock.patch("infer.requests.get", return_value=mock_resp):
            assert infer.server_ready("http://localhost:10000") is False

    def test_returns_false_on_connection_error(self):
        with mock.patch("infer.requests.get", side_effect=requests.ConnectionError):
            assert infer.server_ready("http://localhost:10000") is False

    def test_returns_false_on_timeout(self):
        with mock.patch("infer.requests.get", side_effect=requests.Timeout):
            assert infer.server_ready("http://localhost:10000") is False

    def test_calls_health_endpoint(self):
        with mock.patch("infer.requests.get", side_effect=requests.ConnectionError) as m:
            infer.server_ready("http://myhost:9999")
            m.assert_called_once_with("http://myhost:9999/health", timeout=5)


# ── stop_server ──────────────────────────────────────────────────────────────


class TestStopServer:
    def test_none_process_is_noop(self):
        infer.stop_server(None)  # should not raise

    def test_terminate_and_wait(self):
        proc = mock.Mock()
        proc._log_file = mock.Mock()
        proc.wait.return_value = None
        infer.stop_server(proc)
        proc.terminate.assert_called_once()
        proc.wait.assert_called_once_with(timeout=30)
        proc._log_file.close.assert_called_once()

    def test_kill_on_timeout(self):
        proc = mock.Mock()
        proc._log_file = mock.Mock()
        proc.wait.side_effect = [subprocess.TimeoutExpired("cmd", 30), None]
        infer.stop_server(proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        assert proc.wait.call_count == 2
        proc._log_file.close.assert_called_once()


# ── start_server ─────────────────────────────────────────────────────────────


class TestStartServer:
    def test_reuses_existing_server(self, default_args):
        with mock.patch("infer.server_ready", return_value=True):
            result = infer.start_server(default_args)
        assert result is None

    def test_raises_on_early_exit(self, default_args, tmp_path):
        default_args.server_log = str(tmp_path / "server.log")
        proc = mock.Mock()
        proc.poll.return_value = 1  # exited immediately
        with mock.patch("infer.server_ready", return_value=False), \
             mock.patch("subprocess.Popen", return_value=proc):
            with pytest.raises(RuntimeError, match="exited early"):
                infer.start_server(default_args)

    def test_raises_on_timeout(self, default_args, tmp_path):
        default_args.server_log = str(tmp_path / "server.log")
        proc = mock.Mock()
        proc.poll.return_value = None  # still running but never ready

        original_timeout = infer.SERVER_TIMEOUT
        try:
            infer.SERVER_TIMEOUT = 0  # instant timeout
            with mock.patch("infer.server_ready", return_value=False), \
                 mock.patch("subprocess.Popen", return_value=proc), \
                 mock.patch("infer.stop_server"):
                with pytest.raises(TimeoutError, match="Timed out"):
                    infer.start_server(default_args)
        finally:
            infer.SERVER_TIMEOUT = original_timeout

    def test_success_after_wait(self, default_args, tmp_path):
        default_args.server_log = str(tmp_path / "server.log")
        proc = mock.Mock()
        proc.poll.return_value = None
        proc.pid = 12345
        proc._log_file = mock.Mock()

        call_count = {"n": 0}

        def ready_side_effect(url):
            call_count["n"] += 1
            return call_count["n"] >= 2  # ready on second call

        with mock.patch("infer.server_ready", side_effect=ready_side_effect), \
             mock.patch("subprocess.Popen", return_value=proc), \
             mock.patch("time.sleep"):
            result = infer.start_server(default_args)
        assert result is proc


# ── collect_stream_silent ────────────────────────────────────────────────────


def _make_sse_response(events):
    """Build a mock response whose iter_lines() yields SSE data lines."""
    lines = []
    for ev in events:
        if ev == "[DONE]":
            lines.append(b"data: [DONE]")
        else:
            lines.append(b"data: " + json.dumps(ev).encode())
    resp = mock.Mock()
    resp.iter_lines.return_value = iter(lines)
    return resp


class TestCollectStreamSilent:
    def test_basic_token_collection(self):
        events = [
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"content": " World"}}]},
            "[DONE]",
        ]
        resp = _make_sse_response(events)
        result = infer.collect_stream_silent(resp, None)
        assert result["text"] == "Hello World"
        assert result["tokens"] == 2

    def test_empty_stream(self):
        resp = _make_sse_response(["[DONE]"])
        result = infer.collect_stream_silent(resp, None)
        assert result["text"] == ""
        assert result["tokens"] == 0
        assert result["decode_time"] == 0

    def test_skips_empty_deltas(self):
        events = [
            {"choices": [{"delta": {"content": ""}}]},
            {"choices": [{"delta": {"content": "ok"}}]},
            "[DONE]",
        ]
        resp = _make_sse_response(events)
        result = infer.collect_stream_silent(resp, None)
        assert result["text"] == "ok"
        assert result["tokens"] == 1

    def test_skips_missing_content_key(self):
        events = [
            {"choices": [{"delta": {}}]},
            {"choices": [{"delta": {"content": "hi"}}]},
            "[DONE]",
        ]
        resp = _make_sse_response(events)
        result = infer.collect_stream_silent(resp, None)
        assert result["text"] == "hi"

    def test_skips_malformed_json(self):
        resp = mock.Mock()
        resp.iter_lines.return_value = iter([
            b"data: NOT_JSON",
            b"data: " + json.dumps({"choices": [{"delta": {"content": "x"}}]}).encode(),
            b"data: [DONE]",
        ])
        result = infer.collect_stream_silent(resp, None)
        assert result["text"] == "x"

    def test_writes_to_output_file(self, tmp_path):
        events = [
            {"choices": [{"delta": {"content": "line1\n"}}]},
            {"choices": [{"delta": {"content": "line2"}}]},
            "[DONE]",
        ]
        resp = _make_sse_response(events)
        out = str(tmp_path / "out.md")
        infer.collect_stream_silent(resp, out)
        assert open(out).read() == "line1\nline2"

    def test_handles_blank_lines(self):
        resp = mock.Mock()
        resp.iter_lines.return_value = iter([
            b"",
            b"data: " + json.dumps({"choices": [{"delta": {"content": "a"}}]}).encode(),
            b"",
            b"data: [DONE]",
        ])
        result = infer.collect_stream_silent(resp, None)
        assert result["text"] == "a"

    def test_handles_non_data_lines(self):
        resp = mock.Mock()
        resp.iter_lines.return_value = iter([
            b"event: ping",
            b"data: " + json.dumps({"choices": [{"delta": {"content": "b"}}]}).encode(),
            b"data: [DONE]",
        ])
        result = infer.collect_stream_silent(resp, None)
        assert result["text"] == "b"

    def test_decode_time_zero_for_single_token(self):
        events = [
            {"choices": [{"delta": {"content": "only"}}]},
            "[DONE]",
        ]
        resp = _make_sse_response(events)
        result = infer.collect_stream_silent(resp, None)
        assert result["tokens"] == 1
        assert result["decode_time"] == 0


# ── build_jobs ───────────────────────────────────────────────────────────────


class TestBuildJobs:
    def test_image_dir_mode(self, image_dir, default_args):
        default_args.image_dir = image_dir
        default_args.output_dir = ""
        jobs = infer.build_jobs(default_args)
        assert len(jobs) == 6
        for image_path, output_file in jobs:
            assert output_file is None

    def test_image_dir_with_output(self, image_dir, default_args, tmp_path):
        default_args.image_dir = image_dir
        default_args.output_dir = str(tmp_path / "out")
        jobs = infer.build_jobs(default_args)
        for _, output_file in jobs:
            assert output_file is not None
            assert output_file.endswith(".md")

    def test_raises_without_input(self, default_args):
        with pytest.raises(ValueError, match="Either --image_dir or --pdf"):
            infer.build_jobs(default_args)

    def test_pdf_mode(self, default_args, tmp_path):
        default_args.pdf = "fake.pdf"
        default_args.output_dir = str(tmp_path / "out")
        mock_pages = ["/tmp/page_0001.png", "/tmp/page_0002.png"]
        with mock.patch("infer.pdf_to_images", return_value=mock_pages):
            jobs = infer.build_jobs(default_args)
        assert len(jobs) == 2
        assert jobs[0][1].endswith("fake_page_0001.md")
        assert jobs[1][1].endswith("fake_page_0002.md")

    def test_pdf_mode_no_output(self, default_args):
        default_args.pdf = "doc.pdf"
        default_args.output_dir = ""
        with mock.patch("infer.pdf_to_images", return_value=["/tmp/p.png"]):
            jobs = infer.build_jobs(default_args)
        assert jobs[0][1] is None

    def test_output_stem_flattens_subdirs(self, image_dir, default_args, tmp_path):
        default_args.image_dir = image_dir
        default_args.output_dir = str(tmp_path / "out")
        jobs = infer.build_jobs(default_args)
        output_names = [os.path.basename(o) for _, o in jobs if o]
        sub_outputs = [n for n in output_names if "sub" in n]
        assert len(sub_outputs) == 1
        assert "__" in sub_outputs[0]  # path separator replaced with __


# ── infer_one ────────────────────────────────────────────────────────────────


class TestInferOne:
    def _mock_args(self):
        return argparse.Namespace(image_mode="gundam")

    def test_successful_request(self, tiny_png, tmp_path):
        events = [
            {"choices": [{"delta": {"content": "result"}}]},
            "[DONE]",
        ]
        resp = _make_sse_response(events)
        resp.status_code = 200
        resp.raise_for_status = mock.Mock()
        with mock.patch("infer.requests.post", return_value=resp), \
             mock.patch("infer.get_ngram_processor_str", return_value="fake"):
            result = infer.infer_one(tiny_png, None, self._mock_args(), 1)
        assert result["text"] == "result"
        assert result["tokens"] == 1

    def test_retries_on_502(self, tiny_png):
        bad_resp = mock.Mock()
        bad_resp.status_code = 502

        good_events = [{"choices": [{"delta": {"content": "ok"}}]}, "[DONE]"]
        good_resp = _make_sse_response(good_events)
        good_resp.status_code = 200
        good_resp.raise_for_status = mock.Mock()

        with mock.patch("infer.requests.post", side_effect=[bad_resp, good_resp]), \
             mock.patch("infer.get_ngram_processor_str", return_value="fake"), \
             mock.patch("time.sleep"):
            result = infer.infer_one(tiny_png, None, self._mock_args(), 1)
        assert result["text"] == "ok"

    def test_fails_after_max_retries(self, tiny_png):
        with mock.patch("infer.requests.post", side_effect=requests.ConnectionError("down")), \
             mock.patch("infer.get_ngram_processor_str", return_value="fake"), \
             mock.patch("time.sleep"):
            result = infer.infer_one(tiny_png, None, self._mock_args(), 1)
        assert result["tokens"] == 0
        assert result["text"] == ""

    def test_writes_output_file(self, tiny_png, tmp_path):
        events = [
            {"choices": [{"delta": {"content": "hello"}}]},
            "[DONE]",
        ]
        resp = _make_sse_response(events)
        resp.status_code = 200
        resp.raise_for_status = mock.Mock()
        outfile = str(tmp_path / "result.md")
        with mock.patch("infer.requests.post", return_value=resp), \
             mock.patch("infer.get_ngram_processor_str", return_value="fake"):
            infer.infer_one(tiny_png, outfile, self._mock_args(), 1)
        assert open(outfile).read() == "hello"


# ── pdf_to_images ────────────────────────────────────────────────────────────


class TestPdfToImages:
    def test_converts_pages(self, tmp_path):
        mock_pixmap = mock.Mock()
        mock_pixmap.save = mock.Mock()

        mock_page = mock.Mock()
        mock_page.get_pixmap.return_value = mock_pixmap

        mock_doc = mock.Mock()
        mock_doc.__iter__ = mock.Mock(return_value=iter([mock_page, mock_page]))
        mock_doc.__len__ = mock.Mock(return_value=2)

        fitz_mock = mock.Mock()
        fitz_mock.open.return_value = mock_doc
        fitz_mock.Matrix.return_value = "matrix_obj"

        with mock.patch.dict("sys.modules", {"fitz": fitz_mock}):
            paths = infer.pdf_to_images("test.pdf", dpi=300)

        assert len(paths) == 2
        assert all("page_" in p for p in paths)
        mock_doc.close.assert_called_once()

    def test_custom_dpi(self):
        mock_pixmap = mock.Mock()
        mock_page = mock.Mock()
        mock_page.get_pixmap.return_value = mock_pixmap
        mock_doc = mock.Mock()
        mock_doc.__iter__ = mock.Mock(return_value=iter([mock_page]))
        mock_doc.__len__ = mock.Mock(return_value=1)

        fitz_mock = mock.Mock()
        fitz_mock.open.return_value = mock_doc

        with mock.patch.dict("sys.modules", {"fitz": fitz_mock}):
            infer.pdf_to_images("test.pdf", dpi=150)

        fitz_mock.Matrix.assert_called_once_with(150 / 72, 150 / 72)


# ── parse_args ───────────────────────────────────────────────────────────────


class TestParseArgs:
    def test_defaults(self):
        with mock.patch("sys.argv", ["infer.py"]):
            args = infer.parse_args()
        assert args.image_dir == ""
        assert args.pdf == ""
        assert args.output_dir == "./outputs"
        assert args.concurrency == 8
        assert args.gpu == "0"
        assert args.model_dir == "baidu/Unlimited-OCR"
        assert args.image_mode == "gundam"
        assert args.server_log == "./log/sglang_server.log"

    def test_custom_values(self):
        with mock.patch("sys.argv", [
            "infer.py",
            "--image_dir", "/data/imgs",
            "--output_dir", "/out",
            "--concurrency", "16",
            "--gpu", "0,1",
            "--model_dir", "/models/ocr",
            "--image_mode", "base",
            "--server_log", "/logs/s.log",
        ]):
            args = infer.parse_args()
        assert args.image_dir == "/data/imgs"
        assert args.output_dir == "/out"
        assert args.concurrency == 16
        assert args.gpu == "0,1"
        assert args.model_dir == "/models/ocr"
        assert args.image_mode == "base"
        assert args.server_log == "/logs/s.log"

    def test_pdf_arg(self):
        with mock.patch("sys.argv", ["infer.py", "--pdf", "doc.pdf"]):
            args = infer.parse_args()
        assert args.pdf == "doc.pdf"

    def test_invalid_image_mode(self):
        with mock.patch("sys.argv", ["infer.py", "--image_mode", "invalid"]):
            with pytest.raises(SystemExit):
                infer.parse_args()


# ── run ──────────────────────────────────────────────────────────────────────


class TestRun:
    def test_creates_output_dir(self, default_args, tmp_path):
        out_dir = str(tmp_path / "new_output")
        default_args.output_dir = out_dir
        default_args.image_dir = str(tmp_path)

        with mock.patch("infer.build_jobs", return_value=[]), \
             mock.patch("builtins.print"):
            infer.run(default_args)
        assert os.path.isdir(out_dir)

    def test_collects_results(self, default_args, tmp_path):
        default_args.image_dir = str(tmp_path)
        default_args.output_dir = ""
        jobs = [("/fake/img1.png", None), ("/fake/img2.png", None)]

        mock_result = {"tokens": 10, "decode_time": 1.0, "text": "ok"}
        with mock.patch("infer.build_jobs", return_value=jobs), \
             mock.patch("infer.infer_one", return_value=mock_result), \
             mock.patch("builtins.print"):
            infer.run(default_args)

    def test_prints_summary(self, default_args, tmp_path, capsys):
        default_args.image_dir = str(tmp_path)
        default_args.output_dir = ""
        jobs = [("/fake/img.png", None)]
        mock_result = {"tokens": 50, "decode_time": 2.5, "text": "out"}
        with mock.patch("infer.build_jobs", return_value=jobs), \
             mock.patch("infer.infer_one", return_value=mock_result):
            infer.run(default_args)
        captured = capsys.readouterr()
        assert "Requests: 1/1" in captured.out
        assert "Total tokens: 50" in captured.out


# ── main ─────────────────────────────────────────────────────────────────────


class TestMain:
    def test_orchestration(self):
        mock_args = argparse.Namespace(
            image_dir="/imgs", pdf="", output_dir="./out",
            concurrency=8, gpu="0", model_dir="m",
            image_mode="gundam", server_log="/dev/null",
        )
        with mock.patch("infer.parse_args", return_value=mock_args), \
             mock.patch("infer.start_server", return_value=None) as m_start, \
             mock.patch("infer.run") as m_run, \
             mock.patch("infer.stop_server") as m_stop:
            infer.main()
        m_start.assert_called_once_with(mock_args)
        m_run.assert_called_once_with(mock_args)
        m_stop.assert_called_once_with(None)

    def test_stop_server_called_on_exception(self):
        mock_args = argparse.Namespace(
            image_dir="/imgs", pdf="", output_dir="./out",
            concurrency=8, gpu="0", model_dir="m",
            image_mode="gundam", server_log="/dev/null",
        )
        fake_proc = mock.Mock()
        with mock.patch("infer.parse_args", return_value=mock_args), \
             mock.patch("infer.start_server", return_value=fake_proc), \
             mock.patch("infer.run", side_effect=RuntimeError("boom")), \
             mock.patch("infer.stop_server") as m_stop:
            with pytest.raises(RuntimeError, match="boom"):
                infer.main()
        m_stop.assert_called_once_with(fake_proc)


# ── get_ngram_processor_str ──────────────────────────────────────────────────


class TestGetNgramProcessorStr:
    def test_caches_result(self):
        original = infer.NO_REPEAT_NGRAM_PROCESSOR_STR
        try:
            infer.NO_REPEAT_NGRAM_PROCESSOR_STR = None
            mock_cls = mock.Mock()
            mock_cls.to_str.return_value = "processor_str_value"
            mock_module = mock.Mock()
            mock_module.DeepseekOCRNoRepeatNGramLogitProcessor = mock_cls
            with mock.patch.dict("sys.modules", {
                "sglang": mock.Mock(),
                "sglang.srt": mock.Mock(),
                "sglang.srt.sampling": mock.Mock(),
                "sglang.srt.sampling.custom_logit_processor": mock_module,
            }):
                result1 = infer.get_ngram_processor_str()
                result2 = infer.get_ngram_processor_str()
            assert result1 == "processor_str_value"
            assert result2 == "processor_str_value"
            mock_cls.to_str.assert_called_once()
        finally:
            infer.NO_REPEAT_NGRAM_PROCESSOR_STR = original

    def test_returns_cached_value(self):
        original = infer.NO_REPEAT_NGRAM_PROCESSOR_STR
        try:
            infer.NO_REPEAT_NGRAM_PROCESSOR_STR = "cached"
            assert infer.get_ngram_processor_str() == "cached"
        finally:
            infer.NO_REPEAT_NGRAM_PROCESSOR_STR = original


# ── Module-level constants ───────────────────────────────────────────────────


class TestConstants:
    def test_server_url(self):
        assert infer.SERVER_URL == "http://127.0.0.1:10000"

    def test_port_matches_url(self):
        assert str(infer.PORT) in infer.SERVER_URL

    def test_prompt_set(self):
        assert isinstance(infer.PROMPT, str)
        assert len(infer.PROMPT) > 0

    def test_max_retries_positive(self):
        assert infer.MAX_RETRIES > 0

    def test_context_length(self):
        assert infer.CONTEXT_LENGTH == 32768
