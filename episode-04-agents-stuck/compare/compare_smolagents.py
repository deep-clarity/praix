import json
from smolagents import ToolCallingAgent, Model, tool
from smolagents.models import ChatMessage, MessageRole

SPELL = ["log_level","log-level","Log_Level","LOG_LEVEL","loglevel","log level","Log-Level","LogLevel",
         "LOG-LEVEL","log.level","Log Level","loglevel=","LOGLEVEL","log__level","Log.Level","log_lvl",
         "loglvl","LOG_LVL","logLevel","log-lvl","Loglevel","log_Level"]
@tool
def search_files(text: str) -> str:
    """Search the project for a piece of text.
    Args:
        text: the text to look for
    """
    return f"No line under . contains {text!r}."

class Stubborn(Model):
    def __init__(self): super().__init__(model_id="stubborn-stand-in"); self.n = 0
    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kw):
        if not tools_to_call_from:  # final-answer call after max steps
            return ChatMessage(role=MessageRole.ASSISTANT, content="I could not find the log level.")
        t = SPELL[self.n % len(SPELL)]; self.n += 1
        return ChatMessage(role=MessageRole.ASSISTANT,
            content=json.dumps({"name": "search_files", "arguments": {"text": t}}))
agent = ToolCallingAgent(tools=[search_files], model=Stubborn(), verbosity_level=0)
r = agent.run("Where does this project set its log level, and to what?", return_full_result=True)
print("calls:", agent.model.n, "state:", r.state, "output:", r.output)
