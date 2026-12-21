"""Episode 3: give the agent real tools. Needs only GEMINI_API_KEY.

Run it from inside the folder the agent may look at, for example:
    cd sample-project
    python ../try_it.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from praix.files import ROOT, list_dir, read_file, search_files, write_file
from praix.agent import Agent
from praix.model import ModelClient
from praix.registry import ToolRegistry
from praix.tools import PROMPT_TEMPLATE, calculator, current_time
from praix.web import SOURCES, http_fetch

# The same tools as the book's Chapter 11, minus web_search (it needs a second
# key) and run_shell (a later video). Each tool is one line, and the loop does
# not change.
TOOLS = ToolRegistry()
for function in (calculator, current_time,
                 list_dir, search_files, read_file, write_file, http_fetch):
    TOOLS.tool(function)

PROMPT = PROMPT_TEMPLATE.format(tools=TOOLS.describe(), root=ROOT.name or ".")
PROMPT = PROMPT.replace("web_search finds pages and http_fetch reads one.",
                        "http_fetch reads one web page, given its address.")

QUESTIONS = [
    "Read trip.md, check the weather in each city on wttr.in (add ?format=3 "
    "for a short answer), and write a packing list to notes/packing.md.",
    "Which file in this project sets a timeout, and what is it set to?",
]


def ask(task):
    """Like praix.main.ask, with this episode's tools and one model call per
    step (no streaming), and a longer wait than the book's 30 seconds: on a
    busy day the free Gemini tier can be slow to answer."""
    SOURCES.clear()
    print("you    >", task)
    agent = Agent(client=ModelClient(timeout=120), tools=TOOLS, system=PROMPT,
                  trace=True, stream=False)
    answer = agent.run(task)
    print("\nanswer >", answer)
    report = SOURCES.report(answer)
    if report:
        print(report)
    print()


if __name__ == "__main__":
    for question in sys.argv[1:] or QUESTIONS:
        ask(question)
