import json
import urllib.error
import urllib.request

from .config import MODEL, require_key
from .failure import TRY_AGAIN, Retry


API = "https://generativelanguage.googleapis.com/v1beta/models"


def read_events(response):
    """Yield one parsed object per `data:` line of an SSE stream."""
    for line in response:
        line = line.decode("utf-8").strip()

        if not line or not line.startswith("data:"):
            continue

        payload = line[len("data:"):].strip()

        if payload == "[DONE]":
            return

        yield json.loads(payload)


def event_text(event):
    """Return the text fragment in one event, or an empty string."""
    for candidate in event.get("candidates", []):
        for part in (
            candidate.get("content", {}).get("parts", [])
        ):
            if "text" in part:
                return part["text"]

    return ""


def finish_reason(event):
    """Return why generation stopped, if this event says so."""
    for candidate in event.get("candidates", []):
        if candidate.get("finishReason"):
            return candidate["finishReason"]

    return None


class ModelError(Exception):
    """The model API refused a request, or replied without text."""

    def __init__(
        self,
        message,
        status=None,
        wait=None,
        temporary=False,
    ):
        if status:
            text = f"HTTP {status}: {message}"
        else:
            text = message

        super().__init__(text)

        self.status = status
        self.wait = wait
        self.temporary = temporary


def model_error(problem):
    """Turn Gemini's HTTPError into a ModelError in Gemini's words."""
    try:
        error = json.loads(
            problem.read()
        ).get("error", {})
    except (AttributeError, OSError, ValueError):
        error = {}

    wait = None

    for detail in error.get("details", []):
        if "retryDelay" in detail:
            wait = float(
                detail["retryDelay"].rstrip("s")
            )

    daily = "PerDay" in json.dumps(error)

    return ModelError(
        error.get("message") or problem.reason,
        status=problem.code,
        wait=wait,
        temporary=(
            problem.code in TRY_AGAIN
            and not daily
        ),
    )


def no_text(reason):
    """A failure explaining that the model returned no text."""
    return ModelError(
        "the model sent back no text "
        f"(finish reason: {reason or 'none'})"
    )


def reply_of(data):
    """Return a complete reply's text, or raise ModelError."""
    for candidate in data.get("candidates", []):
        parts = (
            candidate.get("content", {}).get("parts", [])
        )

        text = "".join(
            part.get("text", "")
            for part in parts
        )

        if text.strip():
            return text

    blocked = (
        data.get("promptFeedback", {}).get("blockReason")
    )

    raise no_text(
        finish_reason(data) or blocked
    )


class ModelClient:
    """One place for talking to Gemini."""

    def __init__(
        self,
        model=MODEL,
        timeout=30,
        retry=None,
    ):
        self.model = model
        self.timeout = timeout
        self.key = require_key()
        self.retry = retry or Retry()

    def _url(self, stream=False):
        if stream:
            return (
                f"{API}/{self.model}:"
                "streamGenerateContent?alt=sse"
            )

        return (
            f"{API}/{self.model}:generateContent"
        )

    def _request(
        self,
        contents,
        system,
        stream,
    ):
        """Build the HTTP request."""
        payload = {
            "contents": contents,
        }

        if system is not None:
            payload["systemInstruction"] = {
                "parts": [{"text": system}],
            }

        body = json.dumps(payload).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.key,
        }

        return urllib.request.Request(
            self._url(stream),
            data=body,
            headers=headers,
        )

    def _open(self, request):
        """Open one request; turn Gemini refusals into ModelErrors."""
        try:
            return urllib.request.urlopen(
                request,
                timeout=self.timeout,
            )
        except urllib.error.HTTPError as problem:
            raise model_error(problem) from None

    def _fetch(self, request):
        """Read one complete JSON reply, retrying temporary failures."""

        def once():
            with self._open(request) as response:
                return json.load(response)

        return self.retry.call(once)

    def generate(self, contents, system=None):
        """Send turns and return the complete parsed reply."""
        request = self._request(
            contents,
            system,
            stream=False,
        )

        return self._fetch(request)

    def stream(self, contents, system=None):
        """Send turns and yield each event as it arrives."""
        request = self._request(
            contents,
            system,
            stream=True,
        )

        response = self.retry.call(
            lambda: self._open(request)
        )

        with response:
            yield from read_events(response)

    def count_tokens(self, contents, system=None):
        """Ask Gemini how many tokens a request would use."""
        request = {
            "model": f"models/{self.model}",
            "contents": contents,
        }

        if system is not None:
            request["systemInstruction"] = {
                "parts": [{"text": system}],
            }

        body = json.dumps(
            {
                "generateContentRequest": request,
            }
        ).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.key,
        }

        http = urllib.request.Request(
            f"{API}/{self.model}:countTokens",
            data=body,
            headers=headers,
        )

        return self._fetch(http)["totalTokens"]

    def limits(self):
        """Return Gemini's input and output token limits."""
        http = urllib.request.Request(
            f"{API}/{self.model}",
            headers={
                "x-goog-api-key": self.key,
            },
        )

        data = self._fetch(http)

        return (
            data.get("inputTokenLimit"),
            data.get("outputTokenLimit"),
        )

    def reply_text(self, prompt):
        """Send one prompt and return only its response text."""
        data = self.generate(
            [
                {
                    "parts": [
                        {
                            "text": prompt,
                        }
                    ]
                }
            ]
        )

        return reply_of(data)
