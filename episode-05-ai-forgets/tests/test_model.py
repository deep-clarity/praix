import json
import unittest
from unittest.mock import MagicMock, patch

from praix.model import ModelClient


class ModelClientTest(unittest.TestCase):
    def test_builds_request_and_parses_reply(self):
        fake = {
            "candidates": [
                {"content": {"parts": [{"text": "hi"}]}}
            ]
        }
        seen = {}

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["api_key"] = request.get_header("X-goog-api-key")
            seen["timeout"] = timeout
            seen["body"] = json.loads(
                request.data.decode("utf-8")
            )
            response = MagicMock()
            response.__enter__.return_value = response
            response.read.return_value = json.dumps(fake).encode("utf-8")
            return response

        with patch(
            "praix.model.require_key", return_value="TEST-KEY"
        ), patch("urllib.request.urlopen", fake_urlopen):
            client = ModelClient(model="gemini-3.6-flash")
            text = client.reply_text("hello")

        self.assertTrue(seen["url"].endswith(":generateContent"))
        self.assertNotIn("?key=", seen["url"])
        self.assertEqual(seen["api_key"], "TEST-KEY")
        self.assertEqual(seen["timeout"], 30)
        self.assertEqual(
            seen["body"],
            {"contents": [{"parts": [{"text": "hello"}]}]},
        )
        self.assertEqual(text, "hi")


if __name__ == "__main__":
    unittest.main()
