import json
import urllib.request

from .config import MODEL, require_key


API = "https://generativelanguage.googleapis.com/v1beta/models"


def read_events(response):
    """Yield one parsed object per `data:` line of a server-sent event stream."""
    for line in response:
        line = line.decode("utf-8").strip()
        if not line or not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            return
        yield json.loads(payload)


def event_text(event):
    """The text fragment carried by one event, or an empty string."""
    for candidate in event.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            if "text" in part:
                return part["text"]
    return ""


def finish_reason(event):
    """Why generation stopped, if this event says so."""
    for candidate in event.get("candidates", []):
        if candidate.get("finishReason"):
            return candidate["finishReason"]
    return None


class ModelClient:
    """One place for talking to Gemini."""

    def __init__(self, model=MODEL, timeout=30):
        self.model = model
        self.timeout = timeout
        self.key = require_key()

    def _url(self, stream=False):
        if stream:
            return f"{API}/{self.model}:streamGenerateContent?alt=sse"
        return f"{API}/{self.model}:generateContent"

    def _request(self, contents, system, stream):
        """Build the HTTP request. The only difference is the URL."""
        payload = {"contents": contents}
        if system is not None:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.key,
        }
        return urllib.request.Request(
            self._url(stream), data=body, headers=headers
        )

    def generate(self, contents, system=None):
        """Send a list of turns; wait; return the whole parsed reply."""
        request = self._request(contents, system, stream=False)
        with urllib.request.urlopen(
            request, timeout=self.timeout
        ) as response:
            return json.load(response)

    def stream(self, contents, system=None):
        """Send a list of turns; yield each event of the reply as it arrives."""
        request = self._request(contents, system, stream=True)
        with urllib.request.urlopen(
            request, timeout=self.timeout
        ) as response:
            yield from read_events(response)

    def reply_text(self, prompt):
        """Send one prompt and return only the response text."""
        data = self.generate([{"parts": [{"text": prompt}]}])
        return data["candidates"][0]["content"]["parts"][0]["text"]
