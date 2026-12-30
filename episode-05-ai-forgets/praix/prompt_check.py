"""Put a few tasks to the live model and check its first move."""
import time

from .conversation import Conversation
from .model import ModelClient
from .parser import ToolCallError, parse_tool_call
from .prompt import build_prompt
from .tools import available_tools
from .trace import shorten


ANSWER = "answer"


# Each case is a task and the first move a good prompt should produce:
# the name of a tool, or ANSWER for a reply with no tool at all.
CASES = [
    (
        "What does the zip function do in Python?",
        ANSWER,
    ),
    (
        "Make this sentence plainer: "
        "'We will endeavour to facilitate the remediation of the issue.'",
        ANSWER,
    ),
    (
        "What is today's date?",
        ANSWER,
    ),
    (
        "What is 48627 * 91384?",
        "calculator",
    ),
    (
        "What time is it right now?",
        "current_time",
    ),
    (
        "What files are in this folder?",
        "list_dir",
    ),
    (
        "Show me what README.md says.",
        "read_file",
    ),
]


def first_move(
    client,
    prompt,
    tools,
    task,
):
    """What the model does first: a tool's name, ANSWER, or bad request."""
    chat = Conversation(
        client=client,
        system=prompt,
    )

    reply = chat.send(task)

    try:
        call = parse_tool_call(
            reply,
            tools,
        )
    except ToolCallError:
        return "bad request"

    return (
        ANSWER
        if call is None
        else call.name
    )


def check(
    prompt,
    tools,
    cases=CASES,
    times=3,
    client=None,
    pause=4.0,
):
    """Try every case several times. Print the tally; True if all held."""
    client = client or ModelClient()
    held = 0
    calls = 0

    for task, expected in cases:
        moves = []

        for _ in range(times):
            if calls and pause:
                time.sleep(pause)

            moves.append(
                first_move(
                    client,
                    prompt,
                    tools,
                    task,
                )
            )
            calls += 1

        hits = moves.count(expected)
        held += hits == times

        others = sorted(
            set(moves) - {expected}
        )

        extra = (
            f"  (also {', '.join(others)})"
            if others
            else ""
        )

        print(
            f"{hits}/{times}  "
            f"{expected:<13} "
            f"{shorten(task, 40)}"
            f"{extra}"
        )

    print(
        f"{held} of {len(cases)} "
        "cases held every time"
    )

    return held == len(cases)


def main():
    tools = available_tools()
    prompt = build_prompt(tools)

    succeeded = check(
        prompt,
        tools,
    )

    raise SystemExit(
        0 if succeeded else 1
    )


if __name__ == "__main__":
    main()
