from contextlib import redirect_stdout
import io
import json
import unittest

from praix.agent import Agent, REPEAT_LIMIT
from praix.parser import ToolCall
from praix.registry import ToolRegistry
from praix.tools import plan
from praix.trace import Step, show_trace
from tests.test_agent import ScriptedClient


def lookup(word: str) -> str:
    """Look a word up in a very small dictionary."""

    return {
        "tea": "a drink",
        "drink": "something you swallow",
    }.get(word, "not found")


class Counter:
    """A tool whose answer changes every time it is asked."""

    def __init__(self):
        self.count = 0

    def tick(self) -> str:
        """Count up by one."""

        self.count += 1
        return str(self.count)


def request(name, **args):
    """Write a tool request the way the model writes one."""

    return json.dumps({
        "tool": name,
        "args": args,
    })


class ChainingTest(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.tools.tool(lookup)
        self.tools.tool(plan)

        self.counter = Counter()
        self.tools.tool(self.counter.tick)

    def agent(self, replies, **options):
        """Create an agent whose model replies come from a list."""

        self.client = ScriptedClient(replies)
        return Agent(
            self.client,
            tools=self.tools,
            system="a prompt for testing",
            **options,
        )

    def said(self, call_number):
        """Return the last message sent on one model call."""

        return self.client.calls[
            call_number
        ][-1]["parts"][0]["text"]

    def test_every_step_is_recorded_in_order(self):
        agent = self.agent([
            request(
                "plan",
                steps="look up tea\nlook up drink\nanswer",
            ),
            request("lookup", word="tea"),
            '{"tool": "lookup", "args": {}}',
            request("lookup", word="drink"),
            "Tea is something you swallow.",
        ])

        agent.run("what is tea, really?")

        self.assertEqual(
            [step.kind for step in agent.steps],
            ["tool", "tool", "error", "tool", "answer"],
        )
        self.assertEqual(
            [step.number for step in agent.steps],
            [1, 2, 3, 4, 5],
        )
        self.assertEqual(
            agent.steps[1].call,
            ToolCall("lookup", {"word": "tea"}),
        )
        self.assertIn(
            "a drink",
            agent.steps[1].outcome,
        )

    def test_each_observation_reaches_the_next_request(self):
        agent = self.agent([
            request("lookup", word="tea"),
            request("lookup", word="drink"),
            "Done.",
        ])

        agent.run("chain two lookups")

        self.assertIn(
            "a drink",
            self.said(1),
        )
        self.assertIn(
            "something you swallow",
            self.said(2),
        )

    def test_a_plan_runs_nothing_and_says_how_many_steps(self):
        self.assertEqual(
            plan("one\n\ntwo\nthree\n"),
            "Plan noted: 3 steps. Carry on with the next one.",
        )

    def test_the_same_request_and_result_gets_a_note(self):
        agent = self.agent([
            request("lookup", word="tea"),
            request("lookup", word="tea"),
            "Tea is a drink.",
        ])

        agent.run("what is tea?")

        self.assertEqual(
            agent.steps[1].kind,
            "repeat",
        )
        self.assertIn(
            "same request at step 1",
            self.said(2),
        )

    def test_the_same_request_with_a_new_result_is_not_a_repeat(self):
        agent = self.agent([
            request("tick"),
            request("tick"),
            "Two.",
        ])

        agent.run("count to two")

        self.assertEqual(
            [step.kind for step in agent.steps],
            ["tool", "tool", "answer"],
        )
        self.assertNotIn(
            "NOTE FROM PRAIX",
            self.said(2),
        )

    def test_repeating_too_often_makes_the_next_step_the_last(self):
        replies = [
            request("lookup", word="tea")
        ] * (REPEAT_LIMIT + 1)

        agent = self.agent(
            replies + ["Tea is a drink, as far as I got."]
        )

        answer = agent.run("what is tea?")

        self.assertIn(
            "This is your last step",
            self.said(REPEAT_LIMIT + 1),
        )
        self.assertEqual(
            answer,
            "Tea is a drink, as far as I got.",
        )

    def test_a_run_that_will_not_stop_repeating_says_why_it_stopped(self):
        agent = self.agent(
            [request("lookup", word="tea")] * 10
        )

        answer = agent.run("what is tea?")

        self.assertEqual(
            len(self.client.calls),
            REPEAT_LIMIT + 2,
        )
        self.assertIn(
            "same request and getting the same result",
            answer,
        )

    def test_the_last_step_is_announced(self):
        agent = self.agent(
            [request("tick")] * 3,
            max_steps=3,
        )

        answer = agent.run("count forever")

        self.assertNotIn(
            "last step",
            self.said(1),
        )
        self.assertIn(
            "This is your last step",
            self.said(2),
        )
        self.assertIn(
            "3 steps",
            answer,
        )


class TraceTest(unittest.TestCase):
    def test_the_trace_shows_requests_results_and_totals(self):
        steps = [
            Step(
                1,
                kind="tool",
                call=ToolCall(
                    "lookup",
                    {"word": "tea"},
                ),
                outcome="lookup returned:\na drink",
                seconds=1.2,
                tokens=1500,
            ),
            Step(
                2,
                kind="repeat",
                call=ToolCall(
                    "lookup",
                    {"word": "tea"},
                ),
                outcome="lookup returned:\na drink",
                seconds=0.8,
                tokens=1620,
            ),
            Step(
                3,
                kind="answer",
                reply="Tea is a drink.",
                seconds=0.5,
                tokens=1750,
            ),
        ]

        shown = io.StringIO()

        with redirect_stdout(shown):
            show_trace(steps)

        text = shown.getvalue()

        self.assertIn(
            "lookup(word='tea')",
            text,
        )
        self.assertIn(
            "-> a drink",
            text,
        )
        self.assertIn(
            "=> repeat: a drink",
            text,
        )
        self.assertIn(
            "answer: Tea is a drink.",
            text,
        )
        self.assertIn(
            "3 steps, 2.5s, 4,870 tokens sent in all",
            text,
        )

    def test_a_long_request_keeps_every_argument_name_visible(self):
        steps = [
            Step(
                1,
                kind="tool",
                call=ToolCall(
                    "write_file",
                    {
                        "path": (
                            "notes/"
                            + "long-" * 20
                            + ".md"
                        ),
                        "content": (
                            "a long paragraph " * 30
                        ),
                    },
                ),
                outcome=(
                    "write_file returned:\n"
                    "Wrote notes/long.md."
                ),
            )
        ]

        shown = io.StringIO()

        with redirect_stdout(shown):
            show_trace(steps)

        request_line = next(
            line
            for line in shown.getvalue().splitlines()
            if "write_file(" in line
        )

        self.assertIn(
            "path=",
            request_line,
        )
        self.assertIn(
            "content=",
            request_line,
        )
        self.assertIn(
            "...",
            request_line,
        )


if __name__ == "__main__":
    unittest.main()
