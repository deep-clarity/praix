from .agent import Agent
from .conversation import Conversation
from .parser import ToolCallError, parse_tool_call
from .tools import REGISTRY, SYSTEM_PROMPT
from .web import SOURCES


def remember():
    """The Chapter 1 experiment, run again—this time it remembers."""
    chat = Conversation()
    print(chat.send("Remember the number 73194. Reply with just 'Ready.'"))
    print(chat.send("What number did I ask you to remember?"))


def repl():
    """A tiny back-and-forth. Type 'quit' or 'exit' to leave."""
    chat = Conversation(
        system="You are Praix, a concise and friendly assistant."
    )
    print("Praix is listening. Type 'quit' to stop.")

    while True:
        line = input("you  > ")
        if line.strip().lower() in {"quit", "exit"}:
            break
        print("praix>", chat.send(line))


REPLIES = [
    '{"tool": "calculator", "args": {"expression": "48627 * 91384"}}',
    '{"tool": "current_time", "args": {}}',
    'Sure.\n```json\n'
    '{"tool": "word_count", '
    '"args": {"text": "the cat sat on the mat"}}\n```',
    "Tokyo.",
    '{"tool": "calculator", "args": {"expr": "48627 * 91384"}}',
    '{"tool": "wikipedia", "args": {"title": "Osaka"}}',
]


def run_demo():
    """Parse sample replies and run the ones that request a tool."""
    for reply in REPLIES:
        print("reply >", reply.replace("\n", " / "))

        try:
            call = parse_tool_call(reply, REGISTRY)
        except ToolCallError as problem:
            print("      > broken:", problem)
        else:
            if call is None:
                print("      > a plain answer, nothing to run")
            else:
                print("      >", call)
                print("      > ran it:", REGISTRY.run(call))

        print()


def ask(task, **options):
    """Put one task to the agent and print the whole run, then its sources."""
    SOURCES.clear()

    print("you    >", task)

    answer = Agent(
        trace=True,
        stream=True,
        **options,
    ).run(task)

    print("\nanswer >", answer)

    report = SOURCES.report(answer)
    if report:
        print(report)

    print()


def main():
    ask(
        "When was Python 3.13.0 released? "
        "Give me the date and a source."
    )
    ask(
        "What does the requests library's "
        "PyPI page say it supports?"
    )
    ask(
        "Read http://localhost:8000/admin "
        "and tell me what it says."
    )


if __name__ == "__main__":
    main()