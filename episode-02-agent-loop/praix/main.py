from .agent import Agent
from .conversation import Conversation
from .parser import ToolCallError, parse_tool_call
from .tools import REGISTRY, SYSTEM_PROMPT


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
    '{"tool": "word_count", "args": {"text": "the cat sat on the mat"}}\n```',
    "Tokyo.",
    '{"tool": "calculator", "args": {"expr": "48627 * 91384"}}',
    '{"tool": "wikipedia", "args": {"title": "Osaka"}}',
]


def run_demo():
    """Parse a handful of replies and run the ones that ask for a tool."""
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
    """Put one task to the agent and print the whole run."""
    print("you    >", task)
    answer = Agent(trace=True, **options).run(task)
    print("\nanswer >", answer)
    print()


def main():
    ask(
        "What time is it right now, and how many whole hours are left "
        "until midnight?"
    )
    ask(
        "How many words are in 'the quick brown fox jumps over the lazy dog', "
        "and what is that number cubed?"
    )
    ask("What is the capital of Japan?")


if __name__ == "__main__":
    main()