"""The record and compact display of one agent run."""

from dataclasses import dataclass

from .parser import ToolCall


@dataclass
class Step:
    """One trip round the loop: what the model said, and what came of it."""

    number: int
    reply: str = ""
    kind: str = ""             # tool, repeat, error, answer or no reply
    call: ToolCall = None      # the request, when the reply was one
    outcome: str = ""          # what went back to the model, if anything
    seconds: float = 0.0       # the model call and the tool, together
    tokens: int = 0            # the size of this step's request
    written: int = 0           # reply plus thinking tokens
    problem: Exception = None  # what went wrong, if anything did
    stale: bool = False        # the result showed nothing new


def show_trace(steps, width=52):
    """Print a finished run as a short table: one entry per step."""

    print("step   time  tokens  what happened")

    for step in steps:
        head = (
            f"{step.number:>4} "
            f"{step.seconds:>5.1f}s "
            f"{step.tokens:>7,}  "
        )

        if step.kind == "answer":
            print(
                head
                + "answer: "
                + shorten(step.reply, width - 8)
            )
            continue

        if step.kind == "no reply":
            print(
                head
                + "no reply: "
                + shorten(step.outcome, width - 10)
            )
            continue

        if step.kind == "error":
            print(
                head
                + "bad request: "
                + shorten(step.outcome, width - 13)
            )
            continue

        print(head + request_text(step.call, width))

        if step.kind == "repeat":
            marker = "=> repeat: "
        elif step.stale:
            marker = "~> nothing new: "
        else:
            marker = "-> "

        print(
            " " * len(head)
            + marker
            + shorten(
                result_line(step),
                width - len(marker),
            )
        )

    seconds = sum(step.seconds for step in steps)
    tokens = sum(step.tokens for step in steps)
    written = sum(step.written for step in steps)

    print(
        f"{len(steps)} steps, "
        f"{seconds:.1f}s, "
        f"{tokens:,} tokens sent in all, "
        f"{written:,} written"
    )


def request_text(call, width=52):
    """Write a tool call the way it would appear in Python.

    Share the available room across the arguments, so a long first
    argument cannot hide the ones after it.
    """

    if not call.args:
        return f"{call.name}()"

    fixed = len(call.name) + 2
    fixed += sum(
        len(name) + 1
        for name in call.args
    )
    fixed += 2 * (len(call.args) - 1)

    room = max(
        4,
        (width - fixed) // len(call.args),
    )

    arguments = ", ".join(
        f"{name}={shorten(repr(value), room)}"
        for name, value in call.args.items()
    )

    return shorten(
        f"{call.name}({arguments})",
        width,
    )


def result_line(step):
    """Return the first line of an outcome that says something."""

    lines = [
        line.strip()
        for line in step.outcome.splitlines()
        if line.strip()
    ]

    if (
        lines
        and lines[0] == f"{step.call.name} returned:"
    ):
        lines = lines[1:]

    return (
        lines[0]
        if lines
        else "(nothing came back)"
    )


def shorten(text, width):
    """Return one line, shortened with ... when necessary."""

    text = " ".join(str(text).split())

    if len(text) <= width:
        return text

    return text[:width - 3] + "..."