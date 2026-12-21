"""The loop: send, parse, run, observe, repeat."""
from .conversation import Conversation
from .parser import ToolCallError, parse_tool_call
from .tools import REGISTRY, SYSTEM_PROMPT

MAX_STEPS = 6


def observation(text):
    """Wrap something that happened into a turn the model can read."""
    return f"OBSERVATION\n{text}"


class LiveText:
    """Print a reply as it arrives—unless it becomes a tool request."""

    def __init__(self, label="praix"):
        self.label = label
        self.decided = False
        self.showing = False

    def feed(self, fragment):
        """Take one fragment. Decide once, then print or stay quiet."""
        if not self.decided:
            opening = fragment.lstrip()
            if not opening:
                return
            self.decided = True
            self.showing = not opening.startswith(("{", "`"))

            if self.showing:
                print(
                    f"{self.label:<6} > ",
                    end="",
                    flush=True,
                )

            fragment = opening

        if self.showing:
            print(fragment, end="", flush=True)

    def close(self):
        """End the line if we started one."""
        if self.showing:
            print(flush=True)


class Agent:
    """A model, a set of tools, and the loop that runs between them."""

    def __init__(
        self,
        client=None,
        tools=REGISTRY,
        system=SYSTEM_PROMPT,
        max_steps=MAX_STEPS,
        trace=False,
        stream=False,
    ):
        self.chat = Conversation(client=client, system=system)
        self.tools = tools
        self.max_steps = max_steps
        self.trace = trace
        self.stream = stream

    def run(self, task):
        """Work on one task until the model answers or the steps run out."""
        message = task

        for step in range(1, self.max_steps + 1):
            self._step(step)
            reply = self.think(message)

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

        return (
            f"I stopped after {self.max_steps} steps "
            "without reaching an answer."
        )

    def think(self, message):
        """Make one model call, either silently or as a visible stream."""
        if not self.stream:
            reply = self.chat.send(message)
            self._say("praix", reply)
        else:
            live = LiveText()

            try:
                reply = self.chat.send_stream(
                    message,
                    on_chunk=live.feed,
                )
            finally:
                live.close()

            if not live.showing:
                self._say("praix", reply)

        if self.chat.last_finish != "STOP":
            reason = self.chat.last_finish or "no finish reason"
            self._say("cut", f"generation stopped: {reason}")

        return reply

    def act(self, call):
        """Run one tool call and describe what happened, either way."""
        try:
            result = self.tools.run(call)
        except ToolCallError as problem:
            return str(problem)
        except Exception as problem:
            return (
                f"{call.name} failed with "
                f"{type(problem).__name__}: {problem}"
            )

        return f"{call.name} returned:\n{result}"

    def _step(self, number):
        if self.trace:
            print(f"\nstep {number}")

    def _say(self, label, text):
        """Print one traced line, or block of lines, with a label."""
        if not self.trace:
            return

        lines = str(text).splitlines() or [""]
        print(f"{label:<6} > {lines[0]}")

        for line in lines[1:]:
            print(f"{'':<6} > {line}")