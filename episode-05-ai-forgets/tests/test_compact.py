from copy import deepcopy
import json
import unittest
from unittest import mock

from praix.agent import Agent
from praix.compact import (
    CLEARED,
    KEEP_RESULTS,
    KEEP_STEPS,
    SUMMARY_PROMPT,
    clear_old_results,
    cleared,
    pinned,
    split,
    text_of,
    user_turn,
)
from praix.parser import ToolCall
from praix.registry import ToolRegistry
from praix.trace import Step


def page(number: int) -> str:
    """Read one page of a long document."""
    return (
        f"page {number}\n"
        + "word " * 400
    )


def plan(steps: str) -> str:
    """Write down a plan."""
    return "Plan noted."


def request(name, **args):
    """A tool request, written the way the model writes one."""
    return json.dumps(
        {
            "tool": name,
            "args": args,
        }
    )


def model_turn(text):
    return {
        "role": "model",
        "parts": [{"text": text}],
    }


def result(text):
    return user_turn(
        "OBSERVATION\n" + text
    )


def history(results):
    """A task, then one request and one result for each text."""
    turns = [
        user_turn("read the pages")
    ]

    for number, text in enumerate(
        results,
        start=1,
    ):
        turns.append(
            model_turn(
                request(
                    "page",
                    number=number,
                )
            )
        )
        turns.append(
            result(
                "page returned:\n"
                + text
            )
        )

    return turns


class TwoPartClient:
    """Play the agent and note-writer from separate scripts."""

    def __init__(
        self,
        replies,
        notes=(),
    ):
        self.replies = list(replies)
        self.notes = list(notes)
        self.calls = []

    def generate(
        self,
        contents,
        system=None,
    ):
        self.calls.append(
            (
                system,
                deepcopy(contents),
            )
        )

        script = (
            self.notes
            if system == SUMMARY_PROMPT
            else self.replies
        )

        text = (
            script.pop(0)
            if script
            else "Nothing left."
        )

        return {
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


class ClearingTest(unittest.TestCase):
    def test_old_results_are_cleared_and_the_newest_kept(self):
        turns = history(
            [
                page(number)
                for number in range(1, 5)
            ]
        )

        shrunk = clear_old_results(turns)
        texts = [
            text_of(turn)
            for turn in shrunk
        ]

        self.assertIn(
            "[Praix cleared",
            texts[2],
        )
        self.assertIn(
            "[Praix cleared",
            texts[4],
        )
        self.assertEqual(
            shrunk[-2 * KEEP_RESULTS:],
            turns[-2 * KEEP_RESULTS:],
        )
        self.assertEqual(
            [
                turn["role"]
                for turn in shrunk
            ],
            [
                turn["role"]
                for turn in turns
            ],
        )
        self.assertEqual(
            shrunk[1::2],
            turns[1::2],
        )
        self.assertLess(
            sum(map(len, texts)),
            sum(
                len(text_of(turn))
                for turn in turns
            ),
        )

    def test_a_cleared_result_keeps_its_first_lines(self):
        text = (
            "OBSERVATION\n"
            "page returned:\n"
            "\n"
            "page 1\n"
            + "word " * 400
        )

        self.assertEqual(
            cleared(text).splitlines(),
            [
                "OBSERVATION",
                "page returned:",
                "page 1",
                CLEARED.format(
                    chars=len(text)
                ),
            ],
        )

    def test_a_cleared_result_never_keeps_a_long_line(self):
        text = (
            "OBSERVATION\n"
            "page returned:\n"
            + "x" * 5_000
        )

        self.assertLess(
            len(cleared(text)),
            300,
        )

    def test_small_results_and_the_task_are_left_alone(self):
        turns = history(
            ["short"] * 4
        )
        turns[0] = user_turn(
            "a very long task " * 100
        )

        self.assertEqual(
            clear_old_results(turns),
            turns,
        )

    def test_clearing_twice_changes_nothing_more(self):
        once = clear_old_results(
            history(
                [
                    page(number)
                    for number in range(1, 5)
                ]
            )
        )

        self.assertEqual(
            clear_old_results(once),
            once,
        )


class FoldingTest(unittest.TestCase):
    def test_the_tail_starts_with_a_request(self):
        turns = [
            model_turn(
                "an earlier task's answer"
            )
        ] + history(
            [
                page(number)
                for number in range(1, 5)
            ]
        )

        turns.append(
            model_turn(
                request(
                    "page",
                    number=5,
                )
            )
        )

        before, middle, tail = split(
            turns,
            start=1,
        )

        self.assertEqual(
            before,
            turns[:1],
        )
        self.assertEqual(
            text_of(middle[0]),
            "read the pages",
        )
        self.assertEqual(
            len(tail),
            2 * KEEP_STEPS + 1,
        )
        self.assertEqual(
            tail[0]["role"],
            "model",
        )
        self.assertEqual(
            before + middle + tail,
            turns,
        )

    def test_a_short_history_has_nothing_to_fold(self):
        turns = (
            history([page(1)])
            + [
                model_turn(
                    request(
                        "page",
                        number=2,
                    )
                )
            ]
        )

        _before, middle, _tail = split(
            turns,
            start=0,
        )

        self.assertLess(
            len(middle),
            1 + 2 * KEEP_STEPS,
        )

    def test_the_latest_plan_and_every_change_are_pinned(self):
        steps = [
            Step(
                1,
                kind="tool",
                call=ToolCall(
                    "plan",
                    {"steps": "old plan"},
                ),
                outcome=(
                    "plan returned:\n"
                    "Plan noted: 1 steps."
                ),
            ),
            Step(
                2,
                kind="tool",
                call=ToolCall(
                    "write_file",
                    {
                        "path": "a.md",
                        "content": "x",
                    },
                ),
                outcome=(
                    "write_file returned:\n"
                    "Wrote a.md: 1 lines."
                ),
            ),
            Step(
                3,
                kind="tool",
                call=ToolCall(
                    "plan",
                    {"steps": "new plan"},
                ),
                outcome=(
                    "plan returned:\n"
                    "Plan noted: 1 steps."
                ),
            ),
            Step(
                4,
                kind="error",
                outcome=(
                    "The write_file tool "
                    "needs..."
                ),
            ),
        ]

        text = pinned(steps)

        self.assertIn(
            "new plan",
            text,
        )
        self.assertNotIn(
            "old plan",
            text,
        )
        self.assertIn(
            "step 2: write_file(path='a.md'",
            text,
        )
        self.assertIn(
            "-> Wrote a.md: 1 lines.",
            text,
        )
        self.assertNotIn(
            "step 4",
            text,
        )


class AgentCompactionTest(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.tools.tool(page)
        self.tools.tool(plan)

    def agent(
        self,
        replies,
        notes=(),
        **options,
    ):
        self.client = TwoPartClient(
            replies,
            notes,
        )

        return Agent(
            self.client,
            tools=self.tools,
            system="a prompt for testing",
            **options,
        )

    def reads(self, count):
        return [
            request(
                "page",
                number=number,
            )
            for number in range(
                1,
                count + 1,
            )
        ]

    def sent(self):
        """What the agent sent on each ordinary agent call."""
        return [
            "".join(
                text_of(turn)
                for turn in contents
            )
            for system, contents in self.client.calls
            if system != SUMMARY_PROMPT
        ]

    def test_without_compaction_a_long_run_stops(self):
        agent = self.agent(
            self.reads(6) + ["Done."],
            context_limit=2_000,
            compact=False,
        )

        self.assertIn(
            "I did not reach an answer",
            agent.run("read six"),
        )

    def test_with_compaction_the_same_run_finishes(self):
        agent = self.agent(
            self.reads(6) + ["Done."],
            context_limit=2_000,
        )

        self.assertEqual(
            agent.run("read six"),
            "Done.",
        )
        self.assertIn(
            "[Praix cleared",
            self.sent()[-1],
        )

        for text in self.sent():
            self.assertLessEqual(
                agent.budget.estimate(
                    len(text) + 20
                ),
                2_000,
            )

    def test_the_notes_replace_the_middle_and_keep_the_task(self):
        replies = [
            request(
                "plan",
                steps="read\nanswer",
            )
        ] + self.reads(6)

        agent = self.agent(
            replies + ["Done."],
            ["DONE: read pages 1 to 4"],
            compact=False,
        )
        agent.run("read six pages")

        tail = agent.chat.turns[
            -(2 * KEEP_STEPS + 1):
        ]
        length = len(agent.chat.turns)

        self.assertEqual(
            agent.fold_middle(),
            5,
        )

        turns = agent.chat.turns
        first = text_of(turns[0])

        self.assertTrue(
            first.startswith(
                "read six pages\n\n"
                "NOTE FROM PRAIX\n"
                "To make room, the program "
                "removed steps 1 to 5 "
                "of this task."
            )
        )
        self.assertIn(
            "DONE: read pages 1 to 4",
            first,
        )
        self.assertIn(
            "Your latest plan, as you wrote it:\n"
            "read\nanswer",
            first,
        )
        self.assertEqual(
            turns[1:],
            tail,
        )
        self.assertLess(
            len(turns),
            length,
        )

        roles = [
            turn["role"]
            for turn in turns
        ]
        self.assertTrue(
            all(
                first_role != second_role
                for first_role, second_role
                in zip(
                    roles,
                    roles[1:],
                )
            )
        )

    def test_the_notes_are_written_from_the_record_not_the_history(self):
        agent = self.agent(
            self.reads(6) + ["Done."],
            ["DONE: read"],
            compact=False,
        )
        agent.run("read six pages")

        agent.chat.turns = (
            clear_old_results(
                agent.chat.turns
            )
        )

        with mock.patch(
            "praix.agent.FOLD_FROM",
            0,
        ):
            agent.fold_middle()

        system, contents = (
            self.client.calls[-1]
        )
        self.assertEqual(
            system,
            SUMMARY_PROMPT,
        )

        record = text_of(
            contents[0]
        )
        self.assertIn(
            "STEP 1: WHAT CAME BACK\n"
            "page returned:\n"
            + page(1),
            record,
        )
        self.assertNotIn(
            "[Praix cleared",
            record,
        )

    def test_a_small_middle_is_not_worth_a_summary(self):
        agent = self.agent(
            [
                request(
                    "plan",
                    steps="x",
                )
            ] * 6
            + ["Done."],
            compact=False,
        )
        agent.run("plan a lot")

        calls = len(
            self.client.calls
        )

        self.assertEqual(
            agent.fold_middle(),
            0,
        )
        self.assertEqual(
            len(self.client.calls),
            calls,
        )

    def test_a_failed_summary_leaves_the_history_alone(self):
        agent = self.agent(
            self.reads(6) + ["Done."],
            [""],
            compact=False,
        )
        agent.run("read six pages")

        turns = list(
            agent.chat.turns
        )

        self.assertEqual(
            agent.fold_middle(),
            0,
        )
        self.assertEqual(
            agent.chat.turns,
            turns,
        )

    def test_a_cleared_result_may_be_asked_for_again(self):
        replies = (
            self.reads(4)
            + [
                request(
                    "page",
                    number=1,
                ),
                "Done.",
            ]
        )

        agent = self.agent(
            replies,
            context_limit=2_000,
        )
        agent.run(
            "read four, then page 1 again"
        )

        self.assertIn(
            "[Praix cleared",
            self.sent()[4],
        )
        self.assertEqual(
            agent.steps[4].call,
            ToolCall(
                "page",
                {"number": 1},
            ),
        )
        self.assertEqual(
            agent.steps[4].kind,
            "tool",
        )


if __name__ == "__main__":
    unittest.main()
