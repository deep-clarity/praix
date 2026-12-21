from contextlib import redirect_stdout
from copy import deepcopy
from types import SimpleNamespace
import io
import json
import unittest
from unittest import mock

from praix.agent import Agent
from praix.budget import (
    TokenBudget,
    breakdown,
    characters,
    request_chars,
    show_breakdown,
)
from praix.model import ModelClient
from praix.registry import ToolRegistry


def lookup(word: str) -> str:
    """Look a word up in a very small dictionary."""
    return {
        "tea": "a drink"
    }.get(
        word,
        "not found",
    )


def request(name, **args):
    """A tool request, written the way the model writes one."""
    return json.dumps({
        "tool": name,
        "args": args,
    })


def turn(role, text):
    return {
        "role": role,
        "parts": [{"text": text}],
    }


class MeteredClient:
    """A model stand-in that returns replies from a list, with token counts."""

    def __init__(self, replies, usage=None):
        self.replies = list(replies)
        self.usage = usage
        self.calls = []

    def generate(self, contents, system=None):
        self.calls.append(
            deepcopy(contents)
        )

        text = (
            self.replies.pop(0)
            if self.replies
            else "Nothing left."
        )

        reply = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": text}
                        ]
                    }
                }
            ]
        }

        if self.usage:
            reply["usageMetadata"] = self.usage(
                contents,
                system,
            )

        return reply


class TokenBudgetTest(unittest.TestCase):
    def test_an_estimate_rounds_up(self):
        budget = TokenBudget()

        self.assertEqual(
            budget.estimate(9),
            3,
        )
        self.assertEqual(
            budget.estimate(8),
            2,
        )
        self.assertEqual(
            budget.estimate(0),
            0,
        )

    def test_a_real_count_corrects_the_ratio(self):
        budget = TokenBudget()

        budget.learn(
            1_000,
            200,
        )

        self.assertTrue(
            budget.calibrated
        )
        self.assertEqual(
            budget.estimate(1_000),
            200,
        )

    def test_a_missing_count_teaches_nothing(self):
        budget = TokenBudget()

        budget.learn(
            1_000,
            0,
        )

        self.assertFalse(
            budget.calibrated
        )
        self.assertEqual(
            budget.estimate(1_000),
            250,
        )

    def test_the_verdict_has_three_answers(self):
        budget = TokenBudget(
            limit=1_000,
            tight_at=0.75,
        )

        self.assertEqual(
            budget.verdict(749),
            "ok",
        )
        self.assertEqual(
            budget.verdict(750),
            "tight",
        )
        self.assertEqual(
            budget.verdict(1_000),
            "tight",
        )
        self.assertEqual(
            budget.verdict(1_001),
            "full",
        )

    def test_characters_counts_the_prompt_and_every_text_part(self):
        contents = [
            turn("user", "abcd"),
            {
                "role": "model",
                "parts": [
                    {"text": "ef"},
                    {"other": "xyz"},
                ],
            },
        ]

        self.assertEqual(
            characters(contents, "123"),
            9,
        )
        self.assertEqual(
            characters(contents),
            6,
        )

        chat = SimpleNamespace(
            turns=contents,
            system="123",
        )

        self.assertEqual(
            request_chars(chat, "gh"),
            11,
        )


class BreakdownTest(unittest.TestCase):
    def setUp(self):
        self.chat = SimpleNamespace(
            system="s" * 400,
            turns=[
                turn("user", "t" * 40),
                turn("model", "m" * 40),
                turn(
                    "user",
                    "OBSERVATION\n"
                    "http_fetch returned:\n"
                    + "p" * 1_966,
                ),
                turn("model", "m" * 40),
                turn(
                    "user",
                    "OBSERVATION\n"
                    "There is no file at 'x'.",
                ),
                turn("model", "m" * 40),
                turn(
                    "user",
                    "OBSERVATION\n"
                    "http_fetch returned:\n"
                    + "p" * 1_966,
                ),
            ],
        )

    def test_results_are_grouped_by_tool_and_sorted(self):
        rows = breakdown(
            self.chat,
            TokenBudget(),
        )

        self.assertEqual(
            rows[0],
            ("result: http_fetch", 1_000),
        )
        self.assertEqual(
            rows[1],
            ("system prompt", 100),
        )

        labels = [
            label
            for label, _ in rows
        ]

        self.assertIn(
            "model replies",
            labels,
        )
        self.assertIn(
            "errors and refusals",
            labels,
        )
        self.assertIn(
            "task",
            labels,
        )

    def test_the_table_shows_shares_and_a_total(self):
        shown = io.StringIO()

        with redirect_stdout(shown):
            show_breakdown([
                ("result: http_fetch", 750),
                ("task", 250),
            ])

        text = shown.getvalue()

        self.assertIn(
            "result: http_fetch",
            text,
        )
        self.assertIn(
            "75%",
            text,
        )
        self.assertIn(
            "in all",
            text,
        )
        self.assertIn(
            "1,000",
            text,
        )


class AgentBudgetTest(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.tools.tool(lookup)

    def agent(self, replies, usage=None, **options):
        self.client = MeteredClient(
            replies,
            usage,
        )

        return Agent(
            self.client,
            tools=self.tools,
            system="a prompt for testing",
            **options,
        )

    def said(self, call_number):
        return self.client.calls[
            call_number
        ][-1][
            "parts"
        ][0][
            "text"
        ]

    def test_each_step_records_what_was_written(self):
        def usage(contents, system):
            return {
                "promptTokenCount": 50,
                "candidatesTokenCount": 7,
                "thoughtsTokenCount": 5,
            }

        agent = self.agent(
            ["Tea is a drink."],
            usage,
        )

        agent.run("what is tea?")

        self.assertEqual(
            agent.steps[0].tokens,
            50,
        )
        self.assertEqual(
            agent.steps[0].written,
            12,
        )

    def test_the_real_count_calibrates_the_estimate(self):
        def usage(contents, system):
            return {
                "promptTokenCount": (
                    characters(
                        contents,
                        system,
                    )
                    // 2
                )
            }

        agent = self.agent(
            [
                request(
                    "lookup",
                    word="tea",
                ),
                "A drink.",
            ],
            usage,
        )

        agent.run("what is tea?")

        self.assertTrue(
            agent.budget.calibrated
        )
        self.assertAlmostEqual(
            agent.budget.chars_per_token,
            2.0,
            places=1,
        )

    def test_a_tight_budget_sends_one_note(self):
        replies = [
            request(
                "lookup",
                word=word,
            )
            for word in (
                "tea",
                "cup",
                "pot",
            )
        ]

        agent = self.agent(
            replies + ["Done."]
        )

        agent.budget.tight_at = 0
        agent.run("look up three words")

        notes = [
            number
            for number in range(
                len(self.client.calls)
            )
            if "Before this note"
            in self.said(number)
        ]

        self.assertEqual(
            notes,
            [0],
        )

    def test_the_warning_note_has_to_fit_too(self):
        agent = self.agent(
            ["Tea is a drink."],
            context_limit=20,
        )

        agent.budget.tight_at = 0
        answer = agent.run("what is tea?")

        self.assertEqual(
            self.client.calls,
            [],
        )
        self.assertIn(
            "more than the 20 this run may send",
            answer,
        )

    def test_a_full_budget_stops_before_sending(self):
        agent = self.agent(
            ["Tea is a drink."],
            context_limit=5,
        )

        answer = agent.run(
            "what is tea, in great detail?"
        )

        self.assertEqual(
            self.client.calls,
            [],
        )
        self.assertIn(
            "more than the 5 this run may send",
            answer,
        )

    def test_a_run_that_fills_up_keeps_its_steps(self):
        replies = [
            request(
                "lookup",
                word="tea",
            ),
            "Done.",
        ]

        agent = self.agent(
            replies,
            context_limit=20,
        )

        answer = agent.run(
            "what is tea?"
        )

        self.assertEqual(
            len(self.client.calls),
            1,
        )
        self.assertEqual(
            [
                step.kind
                for step in agent.steps
            ],
            ["tool"],
        )
        self.assertIn(
            "I did not reach an answer",
            answer,
        )


class ModelClientCountTest(unittest.TestCase):
    def reply(self, data, seen):
        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["method"] = request.get_method()
            seen["body"] = (
                json.loads(request.data)
                if request.data
                else None
            )

            response = mock.MagicMock()
            response.__enter__.return_value = response
            response.read.return_value = json.dumps(
                data
            ).encode("utf-8")

            return response

        return fake_urlopen

    def test_count_tokens_sends_the_whole_request(self):
        seen = {}
        fake = self.reply(
            {"totalTokens": 42},
            seen,
        )

        with (
            mock.patch(
                "praix.model.require_key",
                return_value="KEY",
            ),
            mock.patch(
                "urllib.request.urlopen",
                fake,
            ),
        ):
            client = ModelClient(
                model="gemini-3.6-flash"
            )

            count = client.count_tokens(
                [turn("user", "hi")],
                system="be brief",
            )

        self.assertEqual(
            count,
            42,
        )
        self.assertTrue(
            seen["url"].endswith(
                "/gemini-3.6-flash:countTokens"
            )
        )

        inner = seen[
            "body"
        ][
            "generateContentRequest"
        ]

        self.assertEqual(
            inner["model"],
            "models/gemini-3.6-flash",
        )
        self.assertEqual(
            inner["systemInstruction"],
            {
                "parts": [
                    {"text": "be brief"}
                ]
            },
        )
        self.assertEqual(
            inner["contents"],
            [turn("user", "hi")],
        )

    def test_limits_reads_the_model_record(self):
        seen = {}

        fake = self.reply(
            {
                "inputTokenLimit": 1_000,
                "outputTokenLimit": 64,
            },
            seen,
        )

        with (
            mock.patch(
                "praix.model.require_key",
                return_value="KEY",
            ),
            mock.patch(
                "urllib.request.urlopen",
                fake,
            ),
        ):
            limits = ModelClient(
                model="gemini-3.6-flash"
            ).limits()

        self.assertEqual(
            limits,
            (1_000, 64),
        )
        self.assertEqual(
            seen["method"],
            "GET",
        )
        self.assertTrue(
            seen["url"].endswith(
                "/models/gemini-3.6-flash"
            )
        )


if __name__ == "__main__":
    unittest.main()
