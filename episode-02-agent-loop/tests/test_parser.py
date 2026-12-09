import unittest

from praix.parser import (
    ToolCall,
    ToolCallError,
    find_json_object,
    parse_tool_call,
)
from praix.tools import REGISTRY


class FindJsonObjectTest(unittest.TestCase):
    def test_it_finds_a_bare_object(self):
        self.assertEqual(find_json_object('{"a": 1}'), {"a": 1})

    def test_it_ignores_a_preamble_and_a_code_fence(self):
        text = 'Sure, one moment.\n```json\n{"a": 1}\n```'
        self.assertEqual(find_json_object(text), {"a": 1})

    def test_it_handles_braces_inside_strings(self):
        self.assertEqual(
            find_json_object('{"a": "a { brace"}'),
            {"a": "a { brace"},
        )

    def test_it_skips_a_brace_that_starts_nothing(self):
        text = 'the set is { messy, but the request is {"a": 1}'
        self.assertEqual(find_json_object(text), {"a": 1})

    def test_it_returns_none_for_prose(self):
        self.assertIsNone(find_json_object("Tokyo."))

    def test_it_returns_none_for_a_truncated_object(self):
        self.assertIsNone(
            find_json_object('{"tool": "calculator", "args": {"expr')
        )


class ParseToolCallTest(unittest.TestCase):
    def test_it_reads_a_clean_request(self):
        reply = (
            '{"tool": "calculator", '
            '"args": {"expression": "48627 * 91384"}}'
        )
        self.assertEqual(
            parse_tool_call(reply, REGISTRY),
            ToolCall("calculator", {"expression": "48627 * 91384"}),
        )

    def test_it_reads_a_request_wrapped_in_chatter(self):
        reply = (
            "I'll work that out.\n"
            '```json\n{"tool": "calculator", '
            '"args": {"expression": "2 + 2"}}\n```\n'
            "Let me know if you need anything else."
        )
        self.assertEqual(
            parse_tool_call(reply, REGISTRY),
            ToolCall("calculator", {"expression": "2 + 2"}),
        )

    def test_a_plain_answer_is_not_a_tool_call(self):
        self.assertIsNone(parse_tool_call("Tokyo.", REGISTRY))

    def test_other_json_is_not_a_tool_call(self):
        self.assertIsNone(
            parse_tool_call('Here is a config:\n{"port": 8080}', REGISTRY)
        )

    def test_it_rejects_an_unknown_tool(self):
        with self.assertRaises(ToolCallError) as caught:
            parse_tool_call(
                '{"tool": "wikipedia", "args": {"title": "Osaka"}}',
                REGISTRY,
            )
        self.assertIn("calculator", str(caught.exception))

    def test_it_rejects_a_renamed_argument(self):
        with self.assertRaises(ToolCallError) as caught:
            parse_tool_call(
                '{"tool": "calculator", "args": {"expr": "2 + 2"}}',
                REGISTRY,
            )
        self.assertIn("expression", str(caught.exception))

    def test_it_rejects_a_missing_args_object(self):
        with self.assertRaises(ToolCallError):
            parse_tool_call('{"tool": "calculator"}', REGISTRY)

    def test_it_rejects_an_extra_argument(self):
        with self.assertRaises(ToolCallError) as caught:
            parse_tool_call(
                '{"tool": "calculator", '
                '"args": {"expression": "2 + 2", "base": 10}}',
                REGISTRY,
            )
        self.assertIn("base", str(caught.exception))

    def test_it_rejects_a_wrong_type(self):
        with self.assertRaises(ToolCallError) as caught:
            parse_tool_call(
                '{"tool": "calculator", '
                '"args": {"expression": 4443729768}}',
                REGISTRY,
            )
        self.assertIn("str", str(caught.exception))

    def test_it_rejects_args_that_are_not_an_object(self):
        with self.assertRaises(ToolCallError):
            parse_tool_call(
                '{"tool": "calculator", "args": "2 + 2"}',
                REGISTRY,
            )

    def test_it_rejects_a_tool_name_that_is_not_text(self):
        with self.assertRaises(ToolCallError):
            parse_tool_call('{"tool": 7, "args": {}}', REGISTRY)

    def test_a_tool_with_no_arguments_needs_none(self):
        self.assertEqual(
            parse_tool_call(
                '{"tool": "current_time", "args": {}}',
                REGISTRY,
            ),
            ToolCall("current_time", {}),
        )

    def test_an_optional_argument_may_be_left_out(self):
        self.assertEqual(
            parse_tool_call(
                '{"tool": "word_count", "args": {"text": "a b"}}',
                REGISTRY,
            ),
            ToolCall("word_count", {"text": "a b"}),
        )


if __name__ == "__main__":
    unittest.main()
