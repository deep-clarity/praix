import json
import urllib.request
from .config import MODEL, require_key

API = "https://generativelanguage.googleapis.com/v1beta/models"


class ModelClient:
    """One place for talking to Gemini."""

    def __init__(self, model=MODEL, timeout=30):
        self.model = model
        self.timeout = timeout
        self.key = require_key()

    def _url(self):
        return f"{API}/{self.model}:generateContent"

    def generate(self, contents, system=None):
        """Send a list of turns; return the whole parsed reply.

        If `system` is given, it rides in Gemini's top-level
        systemInstruction field, separate from the conversation itself.
        """
        payload = {"contents": contents}
        if system is not None:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.key,
        }
        request = urllib.request.Request(
            self._url(), data=body, headers=headers
        )
        with urllib.request.urlopen(
            request, timeout=self.timeout
        ) as response:
            return json.load(response)
        

    def reply_text(self, prompt):
        """Send one prompt and return only the response text."""
        data = self.generate([{"parts": [{"text": prompt}]}])
        return data["candidates"][0]["content"]["parts"][0]["text"]
