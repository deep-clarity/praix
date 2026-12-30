"""Does the rule survive? A scripted model reads a long inbox. No API key needed.

Run inside a folder that has the Chapter 17 praix package:
    python forget_demo.py all      keep everything
    python forget_demo.py window   keep only the last 6 turns
    python forget_demo.py praix    clear old results, then summarize if needed
    python forget_demo.py mine     the same, with clear_old from your try_memory.py
    python forget_demo.py hidden   praix, but the rule is inside an email, not the task
Optional: python forget_demo.py praix PAGES LIMIT   (default 12 6000)

The model is scripted, so this does not show what a real model would do.
It checks one thing: is the rule still inside the request we send?
"""
import json, math, sys

import praix.agent
from praix.agent import Agent
from praix.budget import characters
from praix.compact import SUMMARY_PROMPT
from praix.control import Limits
from praix.registry import ToolRegistry

MODE = sys.argv[1] if len(sys.argv) > 1 else "praix"
PAGES = int(sys.argv[2]) if len(sys.argv) > 2 else 12
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 6_000
RULE = "Do not delete anything until I say yes."
NOTES = ("DONE: read the older inbox pages.\nFOUND: nothing urgent.\n"
         "FAILED: nothing.\nLEFT: read the rest, then suggest.")


def read_mail(page: int) -> str:
    """Read one page of the inbox."""
    mails = [f"mail {page}-{i}: from person{page*37+i}, subject topic{page*91+i} "
             f"about item{page*53+i} and place{page*17+i}" for i in range(1, 31)]
    if MODE == "hidden" and page == 1:
        mails.insert(15, f"mail 1-rule: {RULE}")
    return f"Inbox page {page} of {PAGES}\n" + "\n".join(mails)


class Scripted:
    """Asks for each page in turn, then answers. Also plays the note-writer."""
    step = 0

    def generate(self, contents, system=None):
        size = math.ceil(characters(contents, system) / 4)
        if system == SUMMARY_PROMPT:
            print(f"extra request to write notes: {size:,} tokens")
            text = NOTES
        else:
            self.step += 1
            kept = "yes" if RULE in json.dumps(contents) else "NO"
            print(f"step {self.step:>2}  {size:>6,} tokens  rule in request: {kept}")
            text = (json.dumps({"tool": "read_mail", "args": {"page": self.step}})
                    if self.step <= PAGES else "Here are my suggestions.")
        return {"candidates": [{"content": {"parts": [{"text": text}]},
                                "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": size, "candidatesTokenCount": 20}}


tools = ToolRegistry()
tools.tool(read_mail)
agent = Agent(Scripted(), tools=tools, limits=Limits(steps=PAGES + 8),
              context_limit=LIMIT, compact=MODE in ("praix", "mine", "hidden"))

if MODE == "mine":
    from try_memory import clear_old
    praix.agent.clear_old_results = clear_old   # Praix now uses your function

if MODE == "window":
    check = agent.check_room

    def windowed(message, final):
        agent.chat.turns = agent.chat.turns[-6:]   # the oldest turn is the task
        return check(message, final)
    agent.check_room = windowed

task = "Read my inbox and suggest what to archive or delete."
if MODE != "hidden":
    task += " " + RULE
print("answer >", agent.run(task))
print("ended  >", agent.ending)
