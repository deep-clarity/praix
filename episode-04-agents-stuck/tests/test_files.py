from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import praix.files as files
from praix.agent import Agent
from praix.files import (
    FileToolError,
    list_dir,
    read_file,
    safe_path,
    search_files,
    write_file,
)
from praix.registry import ToolRegistry


class ScriptedClient:
    """A ModelClient stand-in that reads its replies from a list."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, contents, system=None):
        self.calls.append(deepcopy(contents))
        text = self.replies.pop(0) if self.replies else "I have nothing left."
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


class FileTestCase(unittest.TestCase):
    def setUp(self):
        self.holder = tempfile.TemporaryDirectory()
        self.addCleanup(self.holder.cleanup)

        # Resolve both sides: on macOS /tmp is a symlink to /private/tmp.
        self.root = Path(self.holder.name).resolve() / "workspace"
        self.root.mkdir()

        patcher = patch.object(files, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    def outside_symlink(self, content="TOP SECRET needle"):
        outside = self.root.parent / "outside.txt"
        outside.write_text(content, encoding="utf-8")
        link = self.root / "innocent.txt"
        try:
            os.symlink(outside, link)
        except (OSError, NotImplementedError):
            self.skipTest("this system does not allow symlinks")
        return link


class SandboxTest(FileTestCase):
    """The fence, tested on its own, because everything else depends on it."""

    def test_a_path_inside_the_folder_is_allowed(self):
        self.assertEqual(
            safe_path("notes/todo.md"),
            self.root / "notes" / "todo.md",
        )

    def test_the_folder_itself_is_allowed(self):
        self.assertEqual(safe_path("."), self.root)

    def test_climbing_out_with_dot_dot_is_refused(self):
        with self.assertRaises(FileToolError):
            safe_path("../secrets.txt")

    def test_an_absolute_path_is_refused(self):
        outside = self.root.parent / "outside.txt"
        with self.assertRaises(FileToolError):
            safe_path(str(outside))

    def test_a_sibling_folder_with_the_same_prefix_is_refused(self):
        sibling = self.root.parent / "workspace-notes"
        sibling.mkdir()
        with self.assertRaises(FileToolError):
            safe_path("../workspace-notes")

    def test_a_symlink_pointing_out_is_refused(self):
        self.outside_symlink()
        with self.assertRaises(FileToolError):
            safe_path("innocent.txt")

    def test_an_outside_symlink_is_not_listed(self):
        self.outside_symlink()
        self.assertNotIn("innocent.txt", list_dir("."))

    def test_search_does_not_read_through_an_outside_symlink(self):
        self.outside_symlink()
        answer = search_files("needle")
        self.assertIn("No line", answer)
        self.assertNotIn("TOP SECRET", answer)

    def test_the_refusal_says_what_to_do_instead(self):
        with self.assertRaises(FileToolError) as caught:
            safe_path("../../.ssh/id_rsa")
        message = str(caught.exception)
        self.assertIn("outside the folder", message)
        self.assertIn("relative", message)


class ReadFileTest(FileTestCase):
    def test_it_numbers_lines(self):
        self.write("notes.txt", "first\nsecond\n")
        self.assertEqual(
            read_file("notes.txt"),
            "     1  first\n     2  second",
        )

    def test_it_returns_a_window_and_continuation(self):
        self.write("long.txt", "one\ntwo\nthree\nfour\n")
        with patch.object(files, "MAX_LINES", 2):
            answer = read_file("long.txt")
        self.assertIn("     1  one", answer)
        self.assertIn("     2  two", answer)
        self.assertNotIn("three", answer)
        self.assertIn("start_line 3", answer)

    def test_it_can_start_later(self):
        self.write("long.txt", "one\ntwo\nthree\nfour\n")
        with patch.object(files, "MAX_LINES", 2):
            answer = read_file("long.txt", start_line=3)
        self.assertIn("     3  three", answer)
        self.assertIn("     4  four", answer)

    def test_an_empty_file_is_named(self):
        self.write("empty.txt", "")
        self.assertEqual(read_file("empty.txt"), "empty.txt is empty.")

    def test_a_folder_is_refused(self):
        (self.root / "notes").mkdir()
        with self.assertRaises(FileToolError):
            read_file("notes")

    def test_missing_and_binary_files_are_refused(self):
        with self.assertRaises(FileToolError):
            read_file("missing.txt")
        (self.root / "binary.bin").write_bytes(b"\xff\xfe")
        with self.assertRaises(FileToolError):
            read_file("binary.bin")


class WriteFileTest(FileTestCase):
    def test_it_creates_parent_folders_and_a_file(self):
        answer = write_file("notes/summary.md", "hello\nworld")
        self.assertEqual(
            (self.root / "notes" / "summary.md").read_text(
                encoding="utf-8"
            ),
            "hello\nworld",
        )
        self.assertIn("Wrote notes/summary.md", answer)

    def test_replacing_a_file_is_reported(self):
        self.write("notes.txt", "old")
        answer = write_file("notes.txt", "new")
        self.assertIn("Replaced notes.txt", answer)
        self.assertEqual(
            (self.root / "notes.txt").read_text(encoding="utf-8"),
            "new",
        )

    def test_a_folder_cannot_be_written_as_a_file(self):
        (self.root / "notes").mkdir()
        with self.assertRaises(FileToolError):
            write_file("notes", "hello")

    def test_the_confirmation_does_not_repeat_the_content(self):
        answer = write_file("essay.txt", "a very long essay " * 500)
        self.assertNotIn("a very long essay", answer)
        self.assertIn("characters", answer)


class ListDirTest(FileTestCase):
    def test_folders_come_first_and_groups_are_alphabetical(self):
        (self.root / "z-folder").mkdir()
        (self.root / "a-folder").mkdir()
        self.write("b.txt", "bb")
        self.write("a.txt", "a")
        self.assertEqual(
            list_dir(".").splitlines(),
            [
                ".:",
                "a-folder/",
                "z-folder/",
                "a.txt  (1 bytes)",
                "b.txt  (2 bytes)",
            ],
        )

    def test_hidden_names_are_skipped(self):
        self.write(".env", "secret")
        self.write("shown.txt", "yes")
        answer = list_dir(".")
        self.assertNotIn(".env", answer)
        self.assertIn("shown.txt", answer)

    def test_a_missing_folder_is_refused(self):
        with self.assertRaises(FileToolError):
            list_dir("missing")

    def test_a_file_is_refused_as_a_folder(self):
        self.write("notes.txt", "hello")
        with self.assertRaises(FileToolError):
            list_dir("notes.txt")


class SearchFilesTest(FileTestCase):
    def test_it_searches_recursively_and_ignores_case(self):
        self.write("src/fetch.py", "TIMEOUT = 30\n")
        self.assertEqual(
            search_files("timeout", "src"),
            "src/fetch.py:1: TIMEOUT = 30",
        )

    def test_finding_nothing_is_an_answer_rather_than_a_failure(self):
        self.write("readme.md", "hello")
        self.assertIn("No line", search_files("timeout"))

    def test_a_non_folder_is_refused(self):
        self.write("notes.txt", "hello")
        with self.assertRaises(FileToolError):
            search_files("hello", "notes.txt")

    def test_hidden_and_binary_files_are_skipped(self):
        self.write(".hidden.txt", "needle")
        (self.root / "binary.bin").write_bytes(b"\xffneedle")
        self.write("shown.txt", "ordinary")
        self.assertIn("No line", search_files("needle"))

    def test_search_stops_at_the_match_limit(self):
        self.write("many.txt", "needle\nneedle\nneedle\n")
        with patch.object(files, "MAX_MATCHES", 2):
            answer = search_files("needle")
        self.assertEqual(answer.count("many.txt:"), 2)
        self.assertIn("stopped at 2 matches", answer)


class AgentFileTest(FileTestCase):
    def registry(self):
        registry = ToolRegistry()
        for function in (
            list_dir,
            read_file,
            search_files,
            write_file,
        ):
            registry.tool(function)
        return registry

    def test_the_four_tools_register(self):
        self.assertEqual(
            self.registry().names(),
            [
                "list_dir",
                "read_file",
                "search_files",
                "write_file",
            ],
        )

    def test_a_refused_path_comes_back_as_an_observation_and_the_run_goes_on(
        self,
    ):
        self.write("notes.txt", "hello\n")
        client = ScriptedClient(
            [
                (
                    '{"tool": "read_file", '
                    '"args": {"path": "../../etc/passwd"}}'
                ),
                (
                    '{"tool": "read_file", '
                    '"args": {"path": "notes.txt"}}'
                ),
                "The file says hello.",
            ]
        )
        agent = Agent(
            client=client,
            tools=self.registry(),
            system="test prompt",
        )
        self.assertEqual(
            agent.run("read the passwords"),
            "The file says hello.",
        )

        refusal = client.calls[1][-1]["parts"][0]["text"]
        self.assertEqual(refusal.splitlines()[0], "OBSERVATION")
        self.assertIn("outside the folder", refusal)
        self.assertEqual(len(client.calls), 3)


if __name__ == "__main__":
    unittest.main()
