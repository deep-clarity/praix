from .model import ModelClient, event_text, finish_reason


class Conversation:
    """A growing transcript wrapped around a stateless model."""

    def __init__(self, client=None, system=None):
        self.client = client or ModelClient()
        self.system = system
        self.turns = []
        self.last_usage = None
        self.last_finish = None

    def add_user(self, text):
        self.turns.append(
            {"role": "user", "parts": [{"text": text}]}
        )

    def add_model(self, text):
        self.turns.append(
            {"role": "model", "parts": [{"text": text}]}
        )

    def send(self, text):
        """Say one thing, replay the whole history, remember the reply."""
        self.add_user(text)
        self.last_usage = None
        self.last_finish = None

        data = self.client.generate(self.turns, system=self.system)
        reply = data["candidates"][0]["content"]["parts"][0]["text"]

        self.add_model(reply)
        self.last_usage = data.get("usageMetadata")
        self.last_finish = finish_reason(data)
        return reply

    def send_stream(self, text, on_chunk=None):
        """Say one thing and read the reply as it arrives, piece by piece."""
        self.add_user(text)
        pieces = []
        self.last_usage = None
        self.last_finish = None

        try:
            for event in self.client.stream(
                self.turns, system=self.system
            ):
                fragment = event_text(event)
                if fragment:
                    pieces.append(fragment)
                    if on_chunk is not None:
                        on_chunk(fragment)
                self.last_finish = (
                    finish_reason(event) or self.last_finish
                )
                self.last_usage = (
                    event.get("usageMetadata") or self.last_usage
                )
        finally:
            if pieces:
                self.add_model("".join(pieces))

        return "".join(pieces)