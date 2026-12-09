from .model import ModelClient


class Conversation:
    """A growing transcript wrapped around a stateless model."""

    def __init__(self, client=None, system=None):
        self.client = client or ModelClient()
        self.system = system
        self.turns = []
        self.last_usage = None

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
        data = self.client.generate(self.turns, system=self.system)
        reply = data["candidates"][0]["content"]["parts"][0]["text"]
        self.add_model(reply)
        self.last_usage = data.get("usageMetadata")
        return reply
