"""Before and after: a stubborn stand-in model, with and without the "nothing new" check. No API key needed."""
import json, math, sys
from praix.agent import Agent
from praix.budget import characters
from praix.control import Limits
from praix.registry import ToolRegistry

def search_files(text: str) -> str:
    """Search the project for a piece of text."""
    return f"No line under . contains {text!r}."

SPELLINGS = ["log_level", "log-level", "Log_Level", "LOG_LEVEL", "loglevel", "log level",
             "Log-Level", "LogLevel", "LOG-LEVEL", "log.level", "Log Level", "loglevel="]

class Stubborn:
    """Plays a model that will not let go of one idea. Replies are scripted."""
    def __init__(self, honest_answer):
        self.replies = [json.dumps({"tool": "search_files", "args": {"text": t}}) for t in SPELLINGS]
        self.honest = honest_answer
    def generate(self, contents, system=None):
        last = contents[-1]["parts"][0]["text"]
        text = self.honest if "This is your last step" in last else self.replies.pop(0)
        sent = math.ceil(characters(contents, system) / 4)
        return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": sent, "candidatesTokenCount": 20}}

tools = ToolRegistry(); tools.tool(search_files)
mode = sys.argv[1] if len(sys.argv) > 1 else "after"   # python stuck_demo.py before | after
answer = ("I could not find where this project sets its log level. I searched for several "
          "spellings of log_level and none appear. The setting may have a different name.")
agent = Agent(Stubborn(answer), tools=tools, limits=Limits(), trace=True)
if mode == "before":
    agent.brings_news = lambda step: True   # turn the "nothing new" check off
print("answer >", agent.run("Where does this project set its log level, and to what?"))
print("ended  >", agent.ending)
