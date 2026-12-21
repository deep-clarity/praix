import unittest

from praix.parser import ToolCall, ToolCallError, parse_tool_call
from praix.registry import Tool, ToolRegistry


def shout(word: str, times: int = 1) -> str:
    """Say a word loudly.

    word:  the word to shout
    times: how many times to shout it
    """
    return " ".join([word.upper()] * times)


class ReadingAFunctionTest(unittest.TestCase):
    def setUp(self):
        self.tool = Tool.from_function(shout)

    def test_it_takes_the_name_from_the_function(self):
        self.assertEqual(self.tool.name, "shout")

    def test_it_takes_the_description_from_the_docstring(self):
        self.assertTrue(self.tool.description.startswith("Say a word loudly."))

    def test_it_reads_the_types_from_the_hints(self):
        self.assertEqual(self.tool.parameters, {"word": str, "times": int})

    def test_an_argument_with_a_default_is_optional(self):
        self.assertEqual(self.tool.required, frozenset({"word"}))
        self.assertEqual(self.tool.defaults, {"times": 1})

    def test_the_signature_reads_like_python(self):
        self.assertEqual(
            self.tool.signature,
            "shout(word: str, times: int = 1)",
        )

    def test_it_refuses_a_function_with_no_docstring(self):
        def quiet(word: str) -> str:
            return word

        with self.assertRaises(ValueError):
            Tool.from_function(quiet)

    def test_it_refuses_an_argument_with_no_type_hint(self):
        def loose(word) -> str:
            """Do something with a word."""
            return word

        with self.assertRaises(ValueError):
            Tool.from_function(loose)

    def test_it_refuses_a_type_outside_the_supported_subset(self):
        def listy(words: list) -> str:
            """Do something with several words."""
            return " ".join(words)

        with self.assertRaises(ValueError):
            Tool.from_function(listy)

    def test_it_refuses_star_arguments(self):
        def greedy(*words: str) -> str:
            """Do something with any number of words."""
            return " ".join(words)

        with self.assertRaises(ValueError):
            Tool.from_function(greedy)

    def test_it_refuses_positional_only_arguments(self):
        def positional(word: str, /) -> str:
            """Say a word back."""
            return word

        with self.assertRaises(ValueError):
            Tool.from_function(positional)


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.tools.tool(shout)

    def test_a_registered_tool_is_discoverable(self):
        self.assertIn("shout", self.tools)
        self.assertEqual(self.tools.names(), ["shout"])

    def test_the_decorator_hands_back_the_original_function(self):
        tools = ToolRegistry()

        def echo(word: str) -> str:
            """Say a word back."""
            return word

        self.assertIs(tools.tool(echo), echo)
        self.assertEqual(echo("hello"), "hello")

    def test_it_refuses_two_tools_with_the_same_name(self):
        with self.assertRaises(ValueError):
            self.tools.tool(shout)

    def test_dispatch_calls_the_right_function(self):
        call = ToolCall("shout", {"word": "hello", "times": 2})
        self.assertEqual(self.tools.run(call), "HELLO HELLO")

    def test_dispatch_leaves_out_optional_arguments(self):
        self.assertEqual(
            self.tools.run(ToolCall("shout", {"word": "hi"})),
            "HI",
        )

    def test_boolean_is_not_an_integer_argument(self):
        with self.assertRaises(ToolCallError):
            parse_tool_call(
                '{"tool": "shout", '
                '"args": {"word": "hi", "times": true}}',
                self.tools,
            )

    def test_an_unknown_tool_fails_with_a_message_for_the_model(self):
        with self.assertRaises(ToolCallError) as caught:
            self.tools.run(ToolCall("wikipedia", {"title": "Osaka"}))
        self.assertIn("shout", str(caught.exception))

    def test_the_description_carries_the_signature_and_the_docstring(self):
        described = self.tools.describe()
        self.assertIn("shout(word: str, times: int = 1)", described)
        self.assertIn("Say a word loudly.", described)

    def test_tools_are_described_in_a_stable_order(self):
        @self.tools.tool
        def add_one(number: int) -> str:
            """Add one to a number."""
            return str(number + 1)

        self.assertEqual(self.tools.names(), ["add_one", "shout"])
        described = self.tools.describe()
        self.assertLess(described.index("add_one"), described.index("shout"))


if __name__ == "__main__":
    unittest.main()
