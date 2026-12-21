from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import math
import unittest

from praix.agent import (
    LAST_STEP,
    STALE_NOTE,
    Agent,
)
from praix.budget import characters
from praix.control import (
    Controller,
    Ending,
    Limits,
    is_news,
    line_keys,
    spent,
)
from praix.parser import ToolCall
from praix.registry import ToolRegistry
from praix.trace import (
    Step,
    show_trace,
)


def search(text: str) -> str:
    """Search the project for a piece of text."""

    return (
        f"No line under . contains "
        f"{text!r}."
    )


def lookup(word: str) -> str:
    """Look a word up in a very small dictionary."""

    return {
        "tea": "a drink",
        "cup": "holds tea",
    }.get(
        word,
        "not found",
    )


def write_file(
    path: str,
    content: str,
) -> str:
    """Pretend to write a file."""

    return (
        f"Wrote {path}: "
        f"{len(content)} characters."
    )


def request(name, **args):
    """Write one model tool request."""

    return json.dumps(
        {
            "tool": name,
            "args": args,
        }
    )


class Clock:
    """A clock that only moves when the test moves it."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TimedClient:
    """A scripted model that takes time and reports token counts."""

    def __init__(
        self,
        replies,
        clock=None,
        seconds=0.0,
        written=0,
    ):
        self.replies = list(replies)
        self.clock = clock
        self.seconds = seconds
        self.written = written
        self.calls = []

    def generate(
        self,
        contents,
        system=None,
    ):
        self.calls.append(
            deepcopy(contents)
        )

        if self.clock is not None:
            self.clock.now += (
                self.seconds
            )

        text = (
            self.replies.pop(0)
            if self.replies
            else "Nothing left."
        )

        sent = math.ceil(
            characters(
                contents,
                system,
            )
            / 4
        )

        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": text,
                            }
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": sent,
                "candidatesTokenCount": (
                    self.written
                ),
            },
        }


class NoveltyTest(unittest.TestCase):
    def test_lines_are_compared_by_their_letters_and_digits(self):
        self.assertEqual(
            line_keys(
                "No line contains "
                "'log_level'."
            ),
            line_keys(
                "no line contains "
                "'Log-Level' "
            ),
        )

        self.assertNotEqual(
            line_keys(
                "level = INFO"
            ),
            line_keys(
                "level = DEBUG"
            ),
        )

        self.assertEqual(
            line_keys(
                "\n  \n---\n"
            ),
            set(),
        )

    def test_a_result_is_news_only_if_enough_of_it_is_new(self):
        page = "\n".join(
            f"line {number} of the page"
            for number in range(20)
        )

        seen = line_keys(page)

        self.assertTrue(
            is_news(
                page,
                set(),
            )
        )

        self.assertFalse(
            is_news(
                page,
                seen,
            )
        )

        self.assertFalse(
            is_news(
                page
                + "\nfetched at 10:42",
                seen,
            )
        )

        self.assertTrue(
            is_news(
                "search returned:\n"
                "logging.ini:11: level",
                line_keys(
                    "search returned:"
                ),
            )
        )


class ControllerTest(unittest.TestCase):
    def test_a_step_is_the_last_when_another_would_not_fit_in_time(self):
        clock = Clock()

        control = Controller(
            Limits(
                steps=5,
                seconds=100,
            ),
            clock,
        )

        steps = [
            Step(
                1,
                seconds=30,
            )
        ]

        clock.now = 30

        self.assertIsNone(
            control.last_step(
                steps,
                2,
                0,
            )
        )

        clock.now = 41

        self.assertEqual(
            control.last_step(
                steps,
                2,
                0,
            ),
            "time",
        )

        self.assertIsNone(
            control.must_stop(
                steps,
                0,
            )
        )

        clock.now = 71

        self.assertEqual(
            control.must_stop(
                steps,
                0,
            ),
            "time",
        )

        self.assertEqual(
            Controller(
                Limits(steps=5)
            ).last_step(
                [],
                5,
                0,
            ),
            "steps",
        )

    def test_the_token_budget_counts_what_was_sent_and_written(self):
        steps = [
            Step(
                1,
                tokens=600,
                written=50,
            ),
            Step(
                2,
                tokens=200,
            ),
        ]

        control = Controller(
            Limits(
                tokens=1_000
            )
        )

        self.assertEqual(
            spent(steps),
            850,
        )

        self.assertIsNone(
            control.last_step(
                steps,
                3,
                25,
            )
        )

        self.assertEqual(
            control.last_step(
                steps,
                3,
                26,
            ),
            "tokens",
        )

        self.assertIsNone(
            control.must_stop(
                steps,
                100,
            )
        )

        self.assertEqual(
            control.must_stop(
                steps,
                101,
            ),
            "tokens",
        )

    def test_an_ending_reads_as_a_sentence(self):
        self.assertEqual(
            str(
                Ending(
                    "done",
                    None,
                    1,
                    2.0,
                    1_500,
                )
            ),
            (
                "done: 1 step, "
                "2.0s, 1,500 tokens"
            ),
        )

        self.assertEqual(
            str(
                Ending(
                    "cut short",
                    "time",
                    9,
                    251.0,
                    40_000,
                )
            ),
            (
                "cut short because it was "
                "running out of time: "
                "9 steps, 251.0s, "
                "40,000 tokens"
            ),
        )


class AgentControlTest(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()

        for function in (
            search,
            lookup,
            write_file,
        ):
            self.tools.tool(
                function
            )

    def agent(
        self,
        client,
        system="a prompt for testing",
        **options,
    ):
        self.client = client

        return Agent(
            client,
            tools=self.tools,
            system=system,
            **options,
        )

    def said(self, call_number):
        """Return the last message sent on one model call."""

        return (
            self.client.calls[
                call_number
            ][-1]["parts"][0]["text"]
        )

    def test_an_answer_of_its_own_is_done(self):
        agent = self.agent(
            TimedClient(
                [
                    "Tea is a drink.",
                ]
            )
        )

        self.assertEqual(
            agent.run(
                "what is tea?"
            ),
            "Tea is a drink.",
        )

        self.assertEqual(
            (
                agent.ending.status,
                agent.ending.reason,
            ),
            (
                "done",
                None,
            ),
        )

    def test_a_near_repeat_is_noticed_and_told(self):
        agent = self.agent(
            TimedClient(
                [
                    request(
                        "search",
                        text="log_level",
                    ),
                    request(
                        "search",
                        text="Log-Level",
                    ),
                    "Not found.",
                ]
            )
        )

        agent.run(
            "find the log level"
        )

        self.assertEqual(
            [
                step.stale
                for step in agent.steps[:2]
            ],
            [
                False,
                True,
            ],
        )

        self.assertEqual(
            agent.steps[1].kind,
            "tool",
        )

        self.assertTrue(
            self.said(2).endswith(
                STALE_NOTE
            )
        )

    def test_results_that_show_nothing_new_end_the_run(self):
        spellings = [
            "log_level",
            "log-level",
            "Log_Level",
            "log_level ",
            "LOG LEVEL",
        ]

        agent = self.agent(
            TimedClient(
                [
                    request(
                        "search",
                        text=text,
                    )
                    for text in spellings
                ]
            )
        )

        answer = agent.run(
            "find the log level"
        )

        self.assertEqual(
            len(self.client.calls),
            5,
        )

        self.assertTrue(
            self.said(4).endswith(
                LAST_STEP
            )
        )

        self.assertEqual(
            (
                agent.ending.status,
                agent.ending.reason,
            ),
            (
                "gave up",
                "stalled",
            ),
        )

        self.assertIn(
            "my last 3 results "
            "showed nothing",
            answer,
        )

    def test_the_last_step_comes_while_there_is_time_for_it(self):
        clock = Clock()

        client = TimedClient(
            [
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
            + [
                "Tea is a drink.",
            ],
            clock,
            seconds=70,
        )

        agent = self.agent(
            client,
            clock=clock,
            limits=Limits(
                seconds=300
            ),
        )

        self.assertEqual(
            agent.run(
                "look up three words"
            ),
            "Tea is a drink.",
        )

        self.assertEqual(
            len(client.calls),
            4,
        )

        self.assertTrue(
            self.said(3).endswith(
                LAST_STEP
            )
        )

        self.assertEqual(
            (
                agent.ending.status,
                agent.ending.reason,
            ),
            (
                "cut short",
                "time",
            ),
        )

        self.assertLessEqual(
            agent.ending.seconds,
            300,
        )

    def test_a_task_out_of_time_sends_nothing_more(self):
        clock = Clock()

        client = TimedClient(
            [
                request(
                    "lookup",
                    word="tea",
                ),
                "Done.",
            ],
            clock,
            seconds=400,
        )

        agent = self.agent(
            client,
            clock=clock,
        )

        answer = agent.run(
            "what is tea?"
        )

        self.assertEqual(
            len(client.calls),
            1,
        )

        self.assertEqual(
            agent.ending.reason,
            "time",
        )

        self.assertIn(
            "in the 300 seconds "
            "this task may take. "
            "It had run for 400.",
            answer,
        )

    def test_the_token_budget_is_not_crossed(self):
        client = TimedClient(
            [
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
            + [
                "Done.",
            ],
            written=100,
        )

        agent = self.agent(
            client,
            system="x" * 4_000,
            limits=Limits(
                tokens=2_500
            ),
        )

        answer = agent.run(
            "look up three words"
        )

        self.assertEqual(
            len(client.calls),
            2,
        )

        self.assertLessEqual(
            agent.ending.tokens,
            2_500,
        )

        self.assertEqual(
            agent.ending.reason,
            "tokens",
        )

        self.assertIn(
            "tokens this task may use. "
            "It had used "
            f"{agent.ending.tokens:,}.",
            answer,
        )

    def test_the_step_ceiling_still_holds(self):
        agent = self.agent(
            TimedClient(
                [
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
            ),
            max_steps=3,
        )

        answer = agent.run(
            "look up words forever"
        )

        self.assertEqual(
            (
                agent.ending.status,
                agent.ending.reason,
            ),
            (
                "gave up",
                "steps",
            ),
        )

        self.assertEqual(
            answer,
            (
                "I stopped after 3 steps "
                "without reaching an answer."
            ),
        )

    def test_a_run_that_gives_up_says_what_it_changed(self):
        agent = self.agent(
            TimedClient(
                [
                    request(
                        "write_file",
                        path="a.md",
                        content="hello",
                    ),
                    request(
                        "lookup",
                        word="tea",
                    ),
                ]
            ),
            max_steps=2,
        )

        answer = agent.run(
            "write a note, then keep going"
        )

        self.assertIn(
            "Requests that may have "
            "changed something",
            answer,
        )

        self.assertIn(
            "step 1: "
            "write_file(path='a.md'",
            answer,
        )

        self.assertIn(
            "-> Wrote a.md: "
            "5 characters.",
            answer,
        )


class StaleTraceTest(unittest.TestCase):
    def test_the_trace_marks_a_result_with_nothing_new(self):
        steps = [
            Step(
                1,
                kind="tool",
                call=ToolCall(
                    "lookup",
                    {
                        "word": "x",
                    },
                ),
                outcome=(
                    "lookup returned:\n"
                    "not found"
                ),
                stale=True,
            )
        ]

        shown = io.StringIO()

        with redirect_stdout(shown):
            show_trace(
                steps
            )

        self.assertIn(
            "~> nothing new: not found",
            shown.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
