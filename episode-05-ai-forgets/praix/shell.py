"""Running command line programs, and the gate that stands in front of them."""
import shlex
import subprocess
from pathlib import Path

from .files import ROOT
from .parser import ToolCallError

TIMEOUT = 30
MAX_OUTPUT = 3000


class ShellError(ToolCallError):
    """A command that will not be run, said in words the model can act on."""


# Common shell operators, when the model writes them as separate words.
SHELL_TOKENS = {"|", "||", "&", "&&", ";", ">", ">>", "<", "<<"}

# Exact commands we have reviewed as low-risk. Extra arguments change the
# command, so they change the answer from "allow" to "ask".
ALLOW = {
    ("date",),
    ("git", "status"),
    ("git", "status", "--short"),
}

# Program names Praix refuses when they are requested directly.
NEVER = {
    "chmod",
    "chown",
    "dd",
    "halt",
    "mkfs",
    "reboot",
    "shutdown",
    "su",
    "sudo",
}


def classify(argv):
    """Decide what to do with a command: run it, ask first, or refuse outright."""
    program = Path(argv[0]).name
    if program in NEVER:
        return "refuse"
    if tuple(argv) in ALLOW:
        return "allow"
    return "ask"


def ask_in_terminal(command):
    """Ask the person at the keyboard. Anything but yes means no."""
    print(f"\n  praix wants to run:  {command}")
    answer = input("  allow it? [y/N] ").strip().lower()
    return answer in {"y", "yes"}


# The program asks; the model never does. Swapped out in tests, and by
# anything that runs Praix without a person watching.
CONFIRM = ask_in_terminal


def run_shell(command: str) -> str:
    """Run one command line program and return what it printed.

    command: the program and its arguments, written as one line, for example
             'python -m pytest -q'; it runs in the folder Praix is working in,
             without a shell, so pipes, redirects and wildcards are not available
    """
    try:
        argv = shlex.split(command)
    except ValueError as problem:
        raise ShellError(
            f"I could not read {command!r} as a command ({problem}). "
            "Check the quotes and send it again."
        ) from None

    if not argv:
        raise ShellError("The command was empty. Send a program to run.")

    wanted = SHELL_TOKENS.intersection(argv)
    if wanted:
        listed = ", ".join(sorted(wanted))
        raise ShellError(
            f"{command!r} uses {listed}, which needs a shell, and commands here "
            "run without one. Send one program with its arguments, or use "
            "read_file and search_files instead of a pipeline."
        )

    decision = classify(argv)
    if decision == "refuse":
        raise ShellError(
            f"I will not run {argv[0]!r}. It is on the short list of programs "
            "Praix never runs. Find another way, or tell the person to run it "
            "themselves."
        )
    if decision == "ask" and not CONFIRM(command):
        raise ShellError(
            f"The person at the keyboard was asked about {command!r} and said no. "
            "Do not send it again. Try something else, or tell them what you "
            "needed it for."
        )

    try:
        finished = subprocess.run(
            argv,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
        )
    except FileNotFoundError:
        raise ShellError(
            f"There is no program called {argv[0]!r} on this computer."
        ) from None
    except subprocess.TimeoutExpired as expired:
        return describe_timeout(command, expired)

    return describe(finished)


def output_text(value):
    """Decode partial timeout output, which TimeoutExpired stores as bytes."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def describe_timeout(command, expired):
    """A command that ran out of time is a result too, not a crash."""
    parts = [
        f"{command!r} was still running after {TIMEOUT} seconds, "
        "so it was stopped."
    ]
    out = output_text(expired.stdout).strip()
    err = output_text(expired.stderr).strip()
    if out:
        parts.append(f"stdout before the timeout:\n{clip(out)}")
    if err:
        parts.append(f"stderr before the timeout:\n{clip(err)}")
    parts.append(
        "Do not run it again unchanged. Either run a smaller version "
        "of it, or say in your answer that it takes too long."
    )
    return "\n\n".join(parts)


def clip(text):
    """Keep the start and the end of a long output, and say what was dropped."""
    if len(text) <= MAX_OUTPUT:
        return text
    half = MAX_OUTPUT // 2
    dropped = len(text) - 2 * half
    return (
        f"{text[:half]}\n"
        f"[... {dropped} characters left out of the middle ...]\n"
        f"{text[-half:]}"
    )


def describe(finished):
    """Turn a finished process into one piece of text the model can read."""
    parts = [f"exit code {finished.returncode}"]

    out = finished.stdout.strip()
    err = finished.stderr.strip()
    if out:
        parts.append(f"stdout:\n{clip(out)}")
    if err:
        parts.append(f"stderr:\n{clip(err)}")
    if not out and not err:
        parts.append("It printed nothing.")
    return "\n\n".join(parts)
