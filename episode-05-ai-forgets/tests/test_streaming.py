import io
import json
import unittest
from unittest.mock import patch

from praix.agent import Agent, LiveText, observation
from praix.conversation import Conversation
from praix.model import (
    ModelClient,
    event_text,
    finish_reason,
    read_events,
)
from praix.registry import ToolRegistry


def chunk(text=None, finish=None, usage=None):
    """One streamed event, in Gemini's shape."""
    candidate = {}

    if text is not None:
        candidate["content"] = {
            "parts": [{"text": text}],
            "role": "model",
        }

    if finish is not None:
        candidate["finishReason"] = finish

    event = {"candidates": [candidate]}

    if usage is not None:
        event["usageMetadata"] = usage

    return event


class StreamingClient:
    """A client stand-in that streams canned replies in fragments."""

    def __init__(
        self,
        replies,
        pieces=4,
        fail_after=None,
        finish="STOP",
    ):
        self.replies = list(replies)
        self.pieces = pieces
        self.fail_after = fail_after
        self.finish = finish
        self.calls = []

    def _split(self, text):
        size = max(1, -(-len(text) // self.pieces))
        return [
            text[index:index + size]
            for index in range(0, len(text), size)
        ]

    def stream(self, contents, system=None):
        from copy import deepcopy

        self.calls.append(deepcopy(contents))
        text = (
            self.replies.pop(0)
            if self.replies
            else "I have nothing left."
        )

        for number, fragment in enumerate(
            self._split(text),
            start=1,
        ):
            if (
                self.fail_after is not None
                and number > self.fail_after
            ):
                raise ConnectionError("the stream ended early")

            yield chunk(fragment)

        yield chunk(
            finish=self.finish,
            usage={"totalTokenCount": 12},
        )


class ModelClientStreamTest(unittest.TestCase):
    def test_stream_builds_the_request_and_yields_events(self):
        seen = {}

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["api_key"] = request.get_header(
                "X-goog-api-key"
            )
            seen["timeout"] = timeout
            seen["body"] = json.loads(
                request.data.decode("utf-8")
            )
            return io.BytesIO(b'data: {"n": 1}\n\n')

        contents = [
            {
                "role": "user",
                "parts": [{"text": "hello"}],
            }
        ]

        with patch(
            "praix.model.require_key",
            return_value="TEST-KEY",
        ), patch(
            "urllib.request.urlopen",
            fake_urlopen,
        ):
            client = ModelClient(
                model="gemini-3.6-flash",
                timeout=60,
            )
            events = list(
                client.stream(
                    contents,
                    system="test system",
                )
            )

        self.assertEqual(
            seen["url"],
            client._url(stream=True),
        )
        self.assertTrue(
            seen["url"].endswith(
                ":streamGenerateContent?alt=sse"
            )
        )
        self.assertEqual(seen["api_key"], "TEST-KEY")
        self.assertEqual(seen["timeout"], 60)
        self.assertEqual(
            seen["body"],
            {
                "contents": contents,
                "systemInstruction": {
                    "parts": [{"text": "test system"}]
                },
            },
        )
        self.assertEqual(events, [{"n": 1}])


class ReadEventsTest(unittest.TestCase):
    def test_data_lines_become_objects_and_other_lines_are_skipped(
        self,
    ):
        body = io.BytesIO(
            b": a comment nobody has to read\n\n"
            b'data: {"n": 1}\n\n'
            b"\n"
            b'data: {"n": 2}\n\n'
        )

        self.assertEqual(
            list(read_events(body)),
            [{"n": 1}, {"n": 2}],
        )

    def test_a_done_marker_ends_the_stream(self):
        body = io.BytesIO(
            b'data: {"n": 1}\n\n'
            b"data: [DONE]\n\n"
            b'data: {"n": 2}\n\n'
        )

        self.assertEqual(
            list(read_events(body)),
            [{"n": 1}],
        )

    def test_an_event_with_no_text_yields_an_empty_fragment(
        self,
    ):
        self.assertEqual(
            event_text(chunk(finish="STOP")),
            "",
        )
        self.assertEqual(
            event_text(chunk("hello")),
            "hello",
        )
        self.assertEqual(
            finish_reason(chunk(finish="MAX_TOKENS")),
            "MAX_TOKENS",
        )
        self.assertIsNone(
            finish_reason(chunk("hello"))
        )


class SendStreamTest(unittest.TestCase):
    def test_fragments_arrive_in_order_and_assemble_into_reply(
        self,
    ):
        seen = []
        chat = Conversation(
            StreamingClient(
                ["Tokyo is the capital of Japan."]
            )
        )

        reply = chat.send_stream(
            "capital of Japan?",
            on_chunk=seen.append,
        )

        self.assertEqual("".join(seen), reply)
        self.assertEqual(
            reply,
            "Tokyo is the capital of Japan.",
        )
        self.assertGreater(len(seen), 1)

    def test_the_history_matches_a_waited_for_reply(self):
        chat = Conversation(
            StreamingClient(["Tokyo."])
        )

        chat.send_stream("capital of Japan?")

        self.assertEqual(
            chat.turns,
            [
                {
                    "role": "user",
                    "parts": [
                        {"text": "capital of Japan?"}
                    ],
                },
                {
                    "role": "model",
                    "parts": [{"text": "Tokyo."}],
                },
            ],
        )

    def test_last_event_carries_usage_and_finish_reason(
        self,
    ):
        chat = Conversation(
            StreamingClient(["Tokyo."])
        )

        chat.send_stream("capital of Japan?")

        self.assertEqual(
            chat.last_usage,
            {"totalTokenCount": 12},
        )
        self.assertEqual(
            chat.last_finish,
            "STOP",
        )

    def test_a_broken_stream_records_what_arrived(self):
        chat = Conversation(
            StreamingClient(
                ["abcdefgh"],
                pieces=4,
                fail_after=2,
            )
        )

        with self.assertRaises(ConnectionError):
            chat.send_stream("go")

        self.assertEqual(
            [turn["role"] for turn in chat.turns],
            ["user", "model"],
        )
        self.assertEqual(
            chat.turns[-1]["parts"][0]["text"],
            "abcd",
        )


class LiveTextTest(unittest.TestCase):
    def feed_all(self, fragments):
        import contextlib

        live = LiveText()
        out = io.StringIO()

        with contextlib.redirect_stdout(out):
            for fragment in fragments:
                live.feed(fragment)
            live.close()

        return live, out.getvalue()

    def test_prose_is_printed_as_it_arrives(self):
        live, shown = self.feed_all(
            ["Tok", "yo is the ", "capital."]
        )

        self.assertTrue(live.showing)
        self.assertIn(
            "Tokyo is the capital.",
            shown,
        )

    def test_a_tool_request_is_not_printed(self):
        live, shown = self.feed_all(
            [
                '{"tool": "cur',
                'rent_time", "args": {}}',
            ]
        )

        self.assertFalse(live.showing)
        self.assertEqual(shown, "")

    def test_leading_whitespace_does_not_decide_anything(
        self,
    ):
        live, shown = self.feed_all(
            [
                "\n  ",
                '{"tool": "current_time"',
                ', "args": {}}',
            ]
        )

        self.assertFalse(live.showing)
        self.assertEqual(shown, "")


def double(number: int) -> str:
    """Double a number."""
    return str(number * 2)


class StreamingAgentTest(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.tools.tool(double)

    def agent(self, replies, **options):
        self.client = StreamingClient(replies)

        return Agent(
            self.client,
            tools=self.tools,
            system="a prompt for testing",
            stream=True,
            **options,
        )

    def test_the_loop_is_unchanged_by_streaming(self):
        import contextlib

        agent = self.agent(
            [
                '{"tool": "double", '
                '"args": {"number": 7}}',
                "It is 14.",
            ]
        )

        with contextlib.redirect_stdout(
            io.StringIO()
        ):
            answer = agent.run("double seven")

        self.assertEqual(answer, "It is 14.")
        self.assertEqual(
            len(self.client.calls),
            2,
        )

        turn = self.client.calls[-1][-1]

        self.assertEqual(
            turn["role"],
            "user",
        )
        self.assertEqual(
            turn["parts"][0]["text"],
            observation("double returned:\n14"),
        )
        self.assertEqual(
            [
                turn["role"]
                for turn in agent.chat.turns
            ],
            ["user", "model", "user", "model"],
        )

    def test_only_the_final_answer_reaches_the_screen(
        self,
    ):
        import contextlib

        agent = self.agent(
            [
                '{"tool": "double", '
                '"args": {"number": 7}}',
                "It is 14.",
            ]
        )
        out = io.StringIO()

        with contextlib.redirect_stdout(out):
            agent.run("double seven")

        shown = out.getvalue()

        self.assertIn(
            "It is 14.",
            shown,
        )
        self.assertNotIn(
            '"tool"',
            shown,
        )

    def test_a_non_stop_finish_reason_is_visible_in_trace(
        self,
    ):
        import contextlib

        client = StreamingClient(
            ["This answer was cut"],
            finish="MAX_TOKENS",
        )
        agent = Agent(
            client,
            tools=self.tools,
            system="a prompt for testing",
            stream=True,
            trace=True,
        )
        out = io.StringIO()

        with contextlib.redirect_stdout(out):
            agent.run("say something")

        self.assertIn(
            "cut    > generation stopped: MAX_TOKENS",
            out.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
