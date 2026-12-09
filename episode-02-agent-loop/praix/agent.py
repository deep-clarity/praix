"""The loop: send, parse, run, observe, repeat."""
from .conversation import Conversation
from .parser import ToolCallError, parse_tool_call
from .tools import REGISTRY, SYSTEM_PROMPT

MAX_STEPS = 6


def observation(text):
    """Wrap something that happened into a turn the model can read."""
    return f"OBSERVATION\n{text}"


class Agent:
    """A model, a set of tools, and the loop that runs between them."""

    def __init__(self, client=None, tools=REGISTRY, system=SYSTEM_PROMPT,
                 max_steps=MAX_STEPS, trace=False):
        self.chat = Conversation(client=client, system=system)
        self.tools = tools
        self.max_steps = max_steps
        self.trace = trace

    def run(self, task):
        """Work on one task until the model answers or the steps run out."""
        message = task

        for step in range(1, self.max_steps + 1):
            self._step(step)
            reply = self.chat.send(message)
            self._say("praix", reply)

            try:
                call = parse_tool_call(reply, self.tools)
            except ToolCallError as problem:
                self._say("error", problem)
                message = observation(str(problem))
                continue

            if call is None:
                return reply

            happened = self.act(call)
            self._say("ran", happened)
            message = observation(happened)

        return f"I stopped after {self.max_steps} steps without reaching an answer."

    def act(self, call):
        """Run one tool call and describe what happened, either way."""
        try:
            result = self.tools.run(call)
        except ToolCallError as problem:
            return str(problem)
        except Exception as problem:
            return f"{call.name} failed with {type(problem).__name__}: {problem}"
        return f"{call.name} returned:\n{result}"

    def _step(self, number):
        if self.trace:
            print(f"\nstep {number}")

    def _say(self, label, text):
        """Print one traced line, or block of lines, with a label down the side."""
        if not self.trace:
            return
        lines = str(text).splitlines() or [""]
        print(f"{label:<6} > {lines[0]}")
        for line in lines[1:]:
            print(f"{'':<6} > {line}")
