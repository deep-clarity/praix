from copy import deepcopy
import unittest

from praix.agent import Agent, observation
from praix.registry import ToolRegistry


def double(number: int) -> str:
    """Double a number."""
    return str(number * 2)


def explode(word: str) -> str:
    """Fail on purpose, so the loop has something to survive."""
    raise RuntimeError("the tool broke")


class ScriptedClient:
    """A ModelClient stand-in that reads its replies from a list."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, contents, system=None):
        self.calls.append(deepcopy(contents))
        text = self.replies.pop(0) if self.replies else "I have nothing left."
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.tools.tool(double)
        self.tools.tool(explode)

    def agent(self, replies, **options):
        """An agent wired to a script instead of a network."""
        self.client = ScriptedClient(replies)
        return Agent(
            self.client,
            tools=self.tools,
            system="a prompt for testing",
            **options,
        )

    def last_thing_said(self):
        """The final turn of the most recent request."""
        return self.client.calls[-1][-1]

    def test_a_plain_answer_ends_the_run_at_once(self):
        agent = self.agent(["Tokyo."])
        self.assertEqual(agent.run("What is the capital of Japan?"), "Tokyo.")
        self.assertEqual(len(self.client.calls), 1)

    def test_a_tool_runs_and_its_result_comes_back_as_a_user_turn(self):
        agent = self.agent([
            '{"tool": "double", "args": {"number": 7}}',
            "It is 14.",
        ])
        self.assertEqual(agent.run("double seven"), "It is 14.")

        turn = self.last_thing_said()
        self.assertEqual(turn["role"], "user")
        self.assertEqual(
            turn["parts"][0]["text"],
            observation("double returned:\n14"),
        )

    def test_the_step_ceiling_stops_a_model_that_never_finishes(self):
        agent = self.agent(
            ['{"tool": "double", "args": {"number": 1}}'] * 10,
            max_steps=3,
        )
        answer = agent.run("go forever")
        self.assertEqual(len(self.client.calls), 3)
        self.assertIn("3 steps", answer)

    def test_a_request_for_a_tool_that_does_not_exist_comes_back_as_an_observation(self):
        agent = self.agent([
            '{"tool": "wikipedia", "args": {"title": "Osaka"}}',
            "Sorry, I cannot look that up.",
        ])
        agent.run("tell me about Osaka")
        said = self.last_thing_said()["parts"][0]["text"]
        self.assertIn("There is no tool called 'wikipedia'", said)
        self.assertIn("double", said)

    def test_a_bad_argument_comes_back_as_an_observation(self):
        agent = self.agent([
            '{"tool": "double", "args": {"n": 7}}',
            '{"tool": "double", "args": {"number": 7}}',
            "It is 14.",
        ])
        self.assertEqual(agent.run("double seven"), "It is 14.")
        self.assertEqual(len(self.client.calls), 3)

        turn = self.client.calls[1][-1]
        self.assertEqual(turn["role"], "user")
        self.assertEqual(
            turn["parts"][0]["text"],
            observation(
                "The double tool needs an argument called 'number'. "
                "You sent ['n']. Send the request again with the right "
                "argument names."
            ),
        )

    def test_a_tool_that_raises_becomes_an_observation_and_the_run_carries_on(self):
        agent = self.agent([
            '{"tool": "explode", "args": {"word": "hello"}}',
            "That tool is broken, sorry.",
        ])
        self.assertEqual(
            agent.run("explode something"),
            "That tool is broken, sorry.",
        )
        said = self.last_thing_said()["parts"][0]["text"]
        self.assertIn("RuntimeError", said)
        self.assertIn("the tool broke", said)

    def test_the_conversation_keeps_the_whole_transcript(self):
        agent = self.agent([
            '{"tool": "double", "args": {"number": 7}}',
            "It is 14.",
        ])
        agent.run("double seven")
        self.assertEqual(
            [turn["role"] for turn in agent.chat.turns],
            ["user", "model", "user", "model"],
        )


if __name__ == "__main__":
    unittest.main()
