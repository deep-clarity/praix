from copy import deepcopy
import unittest

from praix.conversation import Conversation


class FakeClient:
    """A stand-in for ModelClient that records what it was asked to send.

    It never touches the network. Give it the replies you want, in order.
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []      # complete snapshots of `contents`
        self.systems = []    # the system prompt seen on each call

    def generate(self, contents, system=None):
        # Snapshot the complete history at the moment of the call.
        self.calls.append(deepcopy(contents))
        self.systems.append(system)
        text = self.replies.pop(0)
        return {
            "candidates": [{"content": {"parts": [{"text": text}]}}],
            "usageMetadata": {"totalTokenCount": 10},
        }


class ConversationTest(unittest.TestCase):
    def test_turns_append_in_order_with_roles(self):
        chat = Conversation(FakeClient([]))
        chat.add_user("first")
        chat.add_model("second")
        self.assertEqual(
            chat.turns,
            [
                {"role": "user", "parts": [{"text": "first"}]},
                {"role": "model", "parts": [{"text": "second"}]},
            ],
        )

    def test_send_records_user_then_model_and_returns_text(self):
        chat = Conversation(FakeClient(["hello there"]))
        reply = chat.send("hi")
        self.assertEqual(reply, "hello there")
        self.assertEqual([t["role"] for t in chat.turns], ["user", "model"])
        self.assertEqual(chat.turns[0]["parts"][0]["text"], "hi")
        self.assertEqual(chat.turns[1]["parts"][0]["text"], "hello there")

    def test_replay_sends_the_whole_history_in_order(self):
        client = FakeClient(["m1", "m2"])
        chat = Conversation(client)
        chat.send("u1")
        chat.send("u2")

        self.assertEqual(
            client.calls[0],
            [{"role": "user", "parts": [{"text": "u1"}]}],
        )

        self.assertEqual(
            client.calls[1],
            [
                {"role": "user", "parts": [{"text": "u1"}]},
                {"role": "model", "parts": [{"text": "m1"}]},
                {"role": "user", "parts": [{"text": "u2"}]},
            ],
        )

    def test_system_prompt_rides_along(self):
        client = FakeClient(["ok"])
        chat = Conversation(client, system="be brief")
        chat.send("hi")
        self.assertEqual(client.systems[0], "be brief")


if __name__ == "__main__":
    unittest.main()
