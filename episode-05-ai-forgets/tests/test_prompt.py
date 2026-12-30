from contextlib import redirect_stdout
from copy import deepcopy
from datetime import date
import io
import re
import unittest
from unittest import mock

from praix.agent import (
    LAST_STEP,
    REPEAT_NOTE,
    STALE_NOTE,
    SUMMARY_NOTE,
    TIGHT_NOTE,
    Agent,
    observation,
)
from praix.compact import CLEARED
from praix.parser import parse_tool_call
from praix.prompt import (
    Context,
    build_prompt,
)
from praix.prompt_check import (
    ANSWER,
    check,
    first_move,
)
from praix.tools import (
    REGISTRY,
    available_tools,
)


CONTEXT = Context(
    date(2026, 9, 30),
    "tidy-invoices",
    "macOS",
)

# The whole prompt is sent again on every step.
MAX_WORDS = 1_600


def headings(prompt):
    """Return every line that is a prompt section heading."""

    return re.findall(
        r"^[A-Z][A-Z ]+$",
        prompt,
        flags=re.MULTILINE,
    )


class ScriptedClient:
    """A model stand-in that returns replies from a list."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(
        self,
        contents,
        system=None,
    ):
        self.calls.append(
            deepcopy(contents)
        )

        text = (
            self.replies.pop(0)
            if self.replies
            else "Nothing left."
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
                    }
                }
            ]
        }


class PromptTest(unittest.TestCase):
    def setUp(self):
        self.prompt = build_prompt(
            REGISTRY,
            CONTEXT,
        )

    def test_the_sections_come_in_order(self):
        self.assertEqual(
            headings(self.prompt),
            [
                "WHO YOU ARE",
                "WHAT A GOOD RESULT LOOKS LIKE",
                "TOOLS",
                "HOW TO ASK FOR A TOOL",
                "WHEN NOT TO USE A TOOL",
                "YOUR FOLDER",
                "RUNNING COMMANDS",
                "FINDING PAGES",
                "CITING SOURCES",
                "WORKING IN STEPS",
                "WHAT COMES BACK",
                "RULES THAT ALWAYS APPLY",
                "CONTEXT",
            ],
        )

    def test_a_section_leaves_with_its_tool(self):
        prompt = build_prompt(
            REGISTRY.without(
                "run_shell"
            ),
            CONTEXT,
        )

        self.assertNotIn(
            "RUNNING COMMANDS",
            prompt,
        )
        self.assertNotIn(
            "run_shell",
            prompt,
        )

    def test_every_example_request_is_one_praix_accepts(self):
        examples = [
            line
            for line in self.prompt.splitlines()
            if line.startswith(
                '{"tool"'
            )
        ]

        self.assertGreaterEqual(
            len(examples),
            2,
        )

        for line in examples:
            self.assertIsNotNone(
                parse_tool_call(
                    line,
                    REGISTRY,
                ),
                line,
            )

    def test_every_header_the_loop_writes_is_explained(self):
        for message in (
            observation("anything"),
            LAST_STEP,
            REPEAT_NOTE,
            TIGHT_NOTE,
            SUMMARY_NOTE,
            STALE_NOTE,
        ):
            header = (
                message.strip()
                .splitlines()[0]
            )

            self.assertIn(
                header,
                self.prompt,
            )

    def test_a_cleared_result_is_explained(self):
        self.assertTrue(
            CLEARED.startswith(
                "[Praix cleared"
            )
        )
        self.assertIn(
            "Praix cleared",
            self.prompt,
        )

    def test_the_context_comes_last_and_changes_nothing_else(self):
        other = Context(
            date(2027, 1, 4),
            "somewhere-else",
            "Linux",
        )

        later = build_prompt(
            REGISTRY,
            other,
        )

        before, _, _ = self.prompt.partition(
            "\nCONTEXT\n"
        )

        self.assertTrue(
            later.startswith(
                before + "\nCONTEXT\n"
            )
        )

        self.assertIn(
            "Today's date: "
            "Wednesday 30 September 2026",
            self.prompt,
        )

        self.assertIn(
            "Today's date: "
            "Monday 4 January 2027",
            later,
        )

    def test_the_prompt_stays_a_sensible_size(self):
        self.assertLess(
            len(self.prompt.split()),
            MAX_WORDS,
        )


class AvailableToolsTest(unittest.TestCase):
    def test_no_search_key_means_no_search_tool(self):
        with mock.patch.dict(
            available_tools.__globals__,
            {
                "search_key": (
                    lambda: None
                )
            },
        ):
            tools = available_tools()

        self.assertNotIn(
            "web_search",
            tools,
        )
        self.assertNotIn(
            "FINDING PAGES",
            build_prompt(
                tools,
                CONTEXT,
            ),
        )

        with mock.patch.dict(
            available_tools.__globals__,
            {
                "search_key": (
                    lambda: "a key"
                )
            },
        ):
            self.assertIn(
                "web_search",
                available_tools(),
            )


class RecordingClient(ScriptedClient):
    """A client that also keeps the system prompt it was sent."""

    def generate(
        self,
        contents,
        system=None,
    ):
        self.system = system

        return super().generate(
            contents,
            system,
        )


class AgentPromptTest(unittest.TestCase):
    def test_the_agent_builds_its_prompt_from_its_own_tools(self):
        client = RecordingClient(
            ["Hello."]
        )

        Agent(
            client,
            tools=REGISTRY.without(
                "run_shell"
            ),
        ).run("hi")

        self.assertIn(
            "\nCONTEXT\n",
            client.system,
        )
        self.assertNotIn(
            "run_shell",
            client.system,
        )

    def test_a_prompt_that_is_given_is_used_as_it_is(self):
        client = RecordingClient(
            ["Hello."]
        )

        Agent(
            client,
            tools=REGISTRY,
            system="just this",
        ).run("hi")

        self.assertEqual(
            client.system,
            "just this",
        )


class PromptCheckTest(unittest.TestCase):
    def test_first_move_names_what_the_model_did(self):
        client = ScriptedClient(
            [
                '{"tool": "current_time", "args": {}}',
                "It is Wednesday.",
                '{"tool": "current_time", '
                '"args": {"zone": "UTC"}}',
            ]
        )

        moves = [
            first_move(
                client,
                "a prompt",
                REGISTRY,
                "what day?",
            )
            for _ in range(3)
        ]

        self.assertEqual(
            moves,
            [
                "current_time",
                ANSWER,
                "bad request",
            ],
        )

    def test_a_case_holds_only_if_it_holds_every_time(self):
        client = ScriptedClient(
            [
                "Four.",
                '{"tool": "calculator", '
                '"args": {"expression": "2 + 2"}}',
            ]
        )

        shown = io.StringIO()

        with redirect_stdout(shown):
            held = check(
                "a prompt",
                REGISTRY,
                [
                    (
                        "2 + 2?",
                        ANSWER,
                    )
                ],
                times=2,
                client=client,
                pause=0,
            )

        self.assertFalse(held)
        self.assertIn(
            "1/2  answer",
            shown.getvalue(),
        )
        self.assertIn(
            "(also calculator)",
            shown.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
