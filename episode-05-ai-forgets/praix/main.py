from .agent import Agent
from .budget import (
    breakdown,
    show_breakdown,
)
from .control import Limits
from .conversation import Conversation
from .parser import (
    ToolCallError,
    parse_tool_call,
)
from .tools import REGISTRY
from .trace import show_trace
from .web import SOURCES


def remember():
    """Run the Chapter 1 experiment again—this time it remembers."""

    chat = Conversation()

    print(
        chat.send(
            "Remember the number 73194. "
            "Reply with just 'Ready.'"
        )
    )

    print(
        chat.send(
            "What number did I ask "
            "you to remember?"
        )
    )


def repl():
    """Run a small conversation until the person types quit or exit."""

    chat = Conversation(
        system=(
            "You are Praix, a concise "
            "and friendly assistant."
        )
    )

    print(
        "Praix is listening. "
        "Type 'quit' to stop."
    )

    while True:
        line = input(
            "you  > "
        )

        if (
            line.strip().lower()
            in {
                "quit",
                "exit",
            }
        ):
            break

        print(
            "praix>",
            chat.send(line),
        )


REPLIES = [
    (
        '{"tool": "calculator", '
        '"args": {"expression": '
        '"48627 * 91384"}}'
    ),
    (
        '{"tool": "current_time", '
        '"args": {}}'
    ),
    (
        "Sure.\n"
        "```json\n"
        '{"tool": "word_count", '
        '"args": {"text": '
        '"the cat sat on the mat"}}\n'
        "```"
    ),
    "Tokyo.",
    (
        '{"tool": "calculator", '
        '"args": {"expr": '
        '"48627 * 91384"}}'
    ),
    (
        '{"tool": "wikipedia", '
        '"args": {"title": "Osaka"}}'
    ),
]


def run_demo():
    """Parse sample replies and run the ones that request a tool."""

    for reply in REPLIES:
        print(
            "reply >",
            reply.replace(
                "\n",
                " / ",
            ),
        )

        try:
            call = parse_tool_call(
                reply,
                REGISTRY,
            )
        except ToolCallError as problem:
            print(
                "      > broken:",
                problem,
            )
        else:
            if call is None:
                print(
                    "      > a plain answer, "
                    "nothing to run"
                )
            else:
                print(
                    "      >",
                    call,
                )
                print(
                    "      > ran it:",
                    REGISTRY.run(call),
                )

        print()


def ask(task, **options):
    """Run one task and print its answer, ending, sources and trace."""

    SOURCES.clear()

    print(
        "you    >",
        task,
    )

    agent = Agent(
        trace=True,
        stream=True,
        **options,
    )

    answer = agent.run(
        task
    )

    print(
        "\nanswer >",
        answer,
    )
    print(
        "ended  >",
        agent.ending,
    )

    report = SOURCES.report(
        answer
    )

    if report:
        print(report)

    print()
    show_trace(
        agent.steps
    )

    print()
    show_breakdown(
        breakdown(
            agent.chat,
            agent.budget,
        )
    )
    print()

    return agent.ending


def main():
    ask(
        "Which Python version does this project need? "
        "Find out when that version stops getting "
        "security fixes, and save a short note about "
        "it to notes/python-support.md.",
        limits=Limits(
            tokens=13_000
        ),
    )


if __name__ == "__main__":
    main()