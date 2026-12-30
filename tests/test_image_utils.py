"""Tests for the remote image loader. No network is used."""
from __future__ import annotations

import sys
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import image_utils  # noqa: E402


class FakeResponse:
    def __init__(self, body=b"", content_type="image/png", content_length=None, chunks=None):
        self.headers = {"Content-Type": content_type}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        self._body = body
        self._chunks = chunks
        self.iterated = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=65536):
        self.iterated = True
        if self._chunks is not None:
            yield from self._chunks
        elif self._body:
            yield self._body


def png_bytes(mode="RGBA", size=(4, 3)) -> bytes:
    buf = BytesIO()
    Image.new(mode, size, (255, 0, 0, 255) if mode == "RGBA" else (255, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


class ImageUrlTests(unittest.TestCase):
    def test_valid_image_is_loaded_and_converted_to_rgb(self):
        body = png_bytes()
        response = FakeResponse(body=body, content_length=len(body))
        with mock.patch.object(image_utils.requests, "get", return_value=response) as get:
            image = image_utils.load_image_from_url("https://example.test/a.png")
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (4, 3))
        kwargs = get.call_args.kwargs
        self.assertTrue(kwargs["stream"])
        self.assertEqual(kwargs["timeout"], image_utils.REQUEST_TIMEOUT)

    def test_non_http_schemes_are_refused_without_a_request(self):
        for url in ("file:///etc/passwd", "ftp://example.test/a.png", "javascript:alert(1)"):
            with mock.patch.object(image_utils.requests, "get") as get:
                with self.assertRaises(ValueError):
                    image_utils.load_image_from_url(url)
            get.assert_not_called()

    def test_content_length_over_cap_is_refused_before_reading(self):
        response = FakeResponse(body=png_bytes(), content_length=101)
        with mock.patch.object(image_utils, "MAX_IMAGE_BYTES", 100):
            with mock.patch.object(image_utils.requests, "get", return_value=response):
                with self.assertRaisesRegex(ValueError, "larger than"):
                    image_utils.load_image_from_url("https://example.test/a.png")
        self.assertFalse(response.iterated)

    def test_streamed_body_over_cap_is_refused_without_content_length(self):
        response = FakeResponse(chunks=[b"x" * 40, b"y" * 40])
        with mock.patch.object(image_utils, "MAX_IMAGE_BYTES", 50):
            with mock.patch.object(image_utils.requests, "get", return_value=response):
                with self.assertRaisesRegex(ValueError, "larger than"):
                    image_utils.load_image_from_url("https://example.test/a.png")
        self.assertTrue(response.iterated)

    def test_non_image_content_type_is_refused(self):
        response = FakeResponse(body=b"<html>hi</html>", content_type="text/html")
        with mock.patch.object(image_utils.requests, "get", return_value=response):
            with self.assertRaisesRegex(ValueError, "non-image"):
                image_utils.load_image_from_url("https://example.test/a.png")

    def test_bad_image_bytes_raise_value_error(self):
        response = FakeResponse(body=b"definitely not an image")
        with mock.patch.object(image_utils.requests, "get", return_value=response):
            with self.assertRaisesRegex(ValueError, "readable image"):
                image_utils.load_image_from_url("https://example.test/a.png")

    def test_empty_response_is_refused(self):
        response = FakeResponse(body=b"", content_length=0)
        with mock.patch.object(image_utils.requests, "get", return_value=response):
            with self.assertRaisesRegex(ValueError, "empty"):
                image_utils.load_image_from_url("https://example.test/a.png")


if __name__ == "__main__":
    unittest.main()
