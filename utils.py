"""Shared utilities for Unlimited-OCR inference pipelines.

Consolidates common functionality (PDF conversion, image encoding, streaming
response collection, health checks, retry logic) used across inference scripts
and examples.
"""

import base64
import json
import os
import tempfile
import time
from typing import IO

import requests


def pdf_to_images(pdf_path: str, dpi: int = 300) -> list[str]:
    """Convert each page of a PDF to a PNG image.

    Returns a list of file paths to the generated images stored in a
    temporary directory.
    """
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    tmp_dir = tempfile.mkdtemp(prefix="pdf_ocr_")
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    image_paths: list[str] = []
    for i, page in enumerate(doc):
        out_path = os.path.join(tmp_dir, f"page_{i + 1:04d}.png")
        page.get_pixmap(matrix=mat).save(out_path)
        image_paths.append(out_path)
    doc.close()
    return image_paths


def encode_image(image_path: str) -> dict:
    """Base64-encode an image file and wrap it in an OpenAI-compatible content block."""
    ext = os.path.splitext(image_path)[1].lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext.lstrip('.')}"
    with open(image_path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def build_content(prompt: str, image_paths: str | list[str]) -> list[dict]:
    """Build the ``content`` list for an OpenAI-style chat message.

    Accepts either a single image path (str) or a list of paths.
    """
    if isinstance(image_paths, str):
        image_paths = [image_paths]
    return [{"type": "text", "text": prompt}] + [encode_image(p) for p in image_paths]


def collect_stream(
    response,
    output_file: str | None = None,
    verbose: bool = False,
) -> dict:
    """Consume a streaming SSE response and return aggregated results.

    Args:
        response: A ``requests.Response`` object with ``stream=True``.
        output_file: Optional path to write the concatenated text output.
        verbose: If True, print tokens as they arrive (like the interactive
            example in the README).

    Returns:
        A dict with keys ``tokens`` (int), ``decode_time`` (float seconds),
        and ``text`` (str).
    """
    chunks: list[str] = []
    token_count = 0
    first_token_time: float | None = None
    f: IO[str] | None = (
        open(output_file, "w", encoding="utf-8") if output_file else None
    )
    try:
        for raw_line in response.iter_lines():
            if not raw_line:
                continue
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
                delta = chunk["choices"][0]["delta"].get("content", "")
            except (json.JSONDecodeError, KeyError):
                continue
            if not delta:
                continue
            if first_token_time is None:
                first_token_time = time.time()
            token_count += 1
            chunks.append(delta)
            if verbose:
                print(delta, end="", flush=True)
            if f:
                f.write(delta)
    finally:
        if f:
            f.close()

    if verbose and chunks:
        print()

    end_time = time.time()
    decode_time = (
        (end_time - first_token_time) if first_token_time and token_count > 1 else 0
    )
    return {"tokens": token_count, "decode_time": decode_time, "text": "".join(chunks)}


def server_ready(server_url: str, timeout: int = 5) -> bool:
    """Return True if the SGLang server health endpoint responds 200."""
    try:
        resp = requests.get(f"{server_url}/health", timeout=timeout)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def retry_request(
    fn,
    max_retries: int = 5,
    backoff_factor: int = 3,
    retryable_status: tuple[int, ...] = (502,),
):
    """Execute *fn* with exponential back-off on failure.

    Args:
        fn: A callable that performs the HTTP request and returns a result.
            It receives the current attempt index (0-based) as its sole argument.
        max_retries: Maximum number of attempts.
        backoff_factor: Multiplier for sleep between retries.
        retryable_status: HTTP status codes that trigger a retry when raised
            inside an ``requests.HTTPError``.

    Returns:
        The return value of *fn* on success.

    Raises:
        The last exception if all retries are exhausted.
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn(attempt)
        except requests.HTTPError as exc:
            last_exc = exc
            if (
                exc.response is not None
                and exc.response.status_code in retryable_status
            ):
                if attempt < max_retries - 1:
                    time.sleep(backoff_factor * (attempt + 1))
                    continue
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_factor * (attempt + 1))
                continue
            raise
    raise last_exc  # type: ignore[misc]
