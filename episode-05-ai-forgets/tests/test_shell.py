from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import praix.shell as shell
from praix.agent import Agent
from praix.registry import Tool, ToolRegistry
from praix.shell import ShellError, classify, clip, run_shell

PYTHON = sys.executable


class ScriptedClient:
    """A model stand-in that returns replies from a prepared list."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, contents, system=None):
        self.calls.append(deepcopy(contents))
        text = self.replies.pop(0)
        return {
            "candidates": [
                {"content": {"parts": [{"text": text}]}}
            ]
        }


class ShellTestCase(unittest.TestCase):
    def setUp(self):
        self.holder = tempfile.TemporaryDirectory()
        self.addCleanup(self.holder.cleanup)

        self.old_root = shell.ROOT
        shell.ROOT = Path(self.holder.name)
        self.addCleanup(setattr, shell, "ROOT", self.old_root)

    def approved(self):
        return patch.object(shell, "CONFIRM", lambda command: True)


class PolicyTest(unittest.TestCase):
    def test_date_is_allowed(self):
        self.assertEqual(classify(["date"]), "allow")

    def test_reviewed_git_status_forms_are_allowed(self):
        self.assertEqual(classify(["git", "status"]), "allow")
        self.assertEqual(classify(["git", "status", "--short"]), "allow")

    def test_extra_date_arguments_ask(self):
        self.assertEqual(classify(["date", "-u"]), "ask")

    def test_git_push_asks(self):
        self.assertEqual(classify(["git", "push"]), "ask")

    def test_destructive_arguments_ask(self):
        self.assertEqual(classify(["git", "branch", "-D", "main"]), "ask")
        self.assertEqual(classify(["find", ".", "-delete"]), "ask")
        self.assertEqual(
            classify(["cat", "/home/user/.aws/credentials"]),
            "ask",
        )

    def test_bare_git_asks(self):
        self.assertEqual(classify(["git"]), "ask")

    def test_an_unknown_program_asks(self):
        self.assertEqual(classify(["python", "-m", "pytest"]), "ask")

    def test_a_never_program_is_refused_even_by_absolute_path(self):
        self.assertEqual(classify(["sudo", "ls"]), "refuse")
        self.assertEqual(classify(["/usr/bin/sudo", "ls"]), "refuse")


class InputTest(ShellTestCase):
    def test_an_empty_command_is_refused(self):
        with self.assertRaisesRegex(ShellError, "empty"):
            run_shell("   ")

    def test_unbalanced_quotes_are_explained(self):
        with self.assertRaisesRegex(ShellError, "Check the quotes"):
            run_shell("echo 'broken")

    def test_a_standalone_shell_operator_is_refused(self):
        with self.assertRaisesRegex(ShellError, "needs a shell"):
            run_shell("echo hello | wc")

    def test_a_missing_program_has_a_clear_message(self):
        with self.approved():
            with self.assertRaisesRegex(ShellError, "There is no program"):
                run_shell("praix-program-that-does-not-exist")


class ConfirmationTest(ShellTestCase):
    def test_an_allowed_command_does_not_ask(self):
        asked = []

        with patch.object(
            shell,
            "CONFIRM",
            lambda command: asked.append(command) or False,
        ):
            run_shell("date")

        self.assertEqual(asked, [])

    def test_an_unknown_command_is_shown_before_it_runs(self):
        asked = []
        command = f'{PYTHON} -c "print(1)"'

        with patch.object(
            shell,
            "CONFIRM",
            lambda text: asked.append(text) or True,
        ):
            run_shell(command)

        self.assertEqual(asked, [command])

    def test_saying_no_stops_the_command(self):
        with patch.object(shell, "CONFIRM", lambda command: False):
            with self.assertRaises(ShellError) as caught:
                run_shell(f'{PYTHON} -c "print(1)"')

        message = str(caught.exception)
        self.assertIn("said no", message)
        self.assertIn("not send it again", message)


class ProcessOutputTest(ShellTestCase):
    def test_stdout_and_zero_exit_code_are_reported(self):
        with self.approved():
            answer = run_shell(f'{PYTHON} -c "print(42)"')

        self.assertIn("exit code 0", answer)
        self.assertIn("stdout:\n42", answer)

    def test_a_nonzero_exit_code_is_a_result(self):
        with self.approved():
            answer = run_shell(
                f'{PYTHON} -c "import sys; sys.exit(3)"'
            )

        self.assertIn("exit code 3", answer)
        self.assertNotIn("so the command failed", answer)

    def test_stderr_is_labelled(self):
        command = (
            f'{PYTHON} -c '
            '"import sys; print(7, file=sys.stderr)"'
        )

        with self.approved():
            answer = run_shell(command)

        self.assertIn("stderr:\n7", answer)

    def test_silence_is_named(self):
        with self.approved():
            answer = run_shell(f'{PYTHON} -c "pass"')

        self.assertIn("It printed nothing.", answer)

    def test_clip_keeps_both_ends(self):
        old_maximum = shell.MAX_OUTPUT
        shell.MAX_OUTPUT = 10
        self.addCleanup(
            setattr,
            shell,
            "MAX_OUTPUT",
            old_maximum,
        )

        answer = clip("abcdefghijklmnop")

        self.assertTrue(answer.startswith("abcde"))
        self.assertTrue(answer.endswith("lmnop"))
        self.assertIn("6 characters", answer)

    def test_there_is_no_shell_expansion(self):
        with self.approved():
            answer = run_shell("echo $HOME")

        self.assertIn("$HOME", answer)


class TimeoutTest(ShellTestCase):
    def test_a_slow_command_is_stopped(self):
        with self.approved(), patch.object(shell, "TIMEOUT", 1):
            answer = run_shell(
                f'{PYTHON} -c "import time; time.sleep(30)"'
            )

        self.assertIn("still running", answer)
        self.assertIn("stopped", answer)

    def test_partial_stdout_and_stderr_are_decoded(self):
        code = (
            "import sys,time;"
            "print(42);"
            "print(43,file=sys.stderr);"
            "time.sleep(30)"
        )
        command = f'{PYTHON} -u -c "{code}"'

        with self.approved(), patch.object(shell, "TIMEOUT", 1):
            answer = run_shell(command)

        self.assertIn("stdout before the timeout", answer)
        self.assertIn("stderr before the timeout", answer)
        self.assertIn("42", answer)
        self.assertIn("43", answer)


class IntegrationTest(ShellTestCase):
    def test_a_refusal_becomes_an_observation_and_the_run_recovers(self):
        tools = ToolRegistry()
        tools.tool(run_shell)

        client = ScriptedClient([
            '{"tool": "run_shell", "args": {"command": "sudo reboot"}}',
            '{"tool": "run_shell", "args": {"command": "date"}}',
            "I read the clock instead.",
        ])

        agent = Agent(
            client,
            tools=tools,
            system="a prompt for testing",
        )

        self.assertEqual(
            agent.run("reboot the machine"),
            "I read the clock instead.",
        )

        refusal = client.calls[1][-1]["parts"][0]["text"]
        self.assertEqual(refusal.splitlines()[0], "OBSERVATION")
        self.assertIn("never runs", refusal)
        self.assertEqual(len(client.calls), 3)


class RegistryShapeTest(unittest.TestCase):
    def test_the_model_cannot_ask_to_skip_the_gate(self):
        tool = Tool.from_function(run_shell)

        self.assertEqual(set(tool.parameters), {"command"})
        self.assertIn("without a shell", tool.description)


if __name__ == "__main__":
    unittest.main()
