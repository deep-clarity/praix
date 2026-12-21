"""The loop: send, parse, run, observe, repeat."""

import time

from dataclasses import replace

from .budget import (
    CONTEXT_BUDGET,
    TokenBudget,
    characters,
    request_chars,
)
from .compact import (
    FOLD_FROM,
    KEEP_STEPS,
    changes,
    clear_old_results,
    pinned,
    split,
    summarize,
    text_of,
    transcript,
    user_turn,
)
from .control import (
    FAILURE_LIMIT,
    MAX_STEPS,
    REPEAT_LIMIT,
    WHY,
    Controller,
    Ending,
    Limits,
    is_news,
    line_keys,
    spent,
)
from .conversation import Conversation
from .failure import (
    Breaker,
    advice,
    describe,
    temporary,
)
from .parser import (
    ToolCallError,
    parse_tool_call,
)
from .prompt import build_prompt
from .tools import available_tools
from .trace import Step


LAST_STEP = """

NOTE FROM PRAIX
This is your last step. Do not ask for another tool. Write your final
answer now from what you already have, and say plainly what is unfinished."""

REPEAT_NOTE = """

NOTE FROM PRAIX
You made this same request at step {number} and got the same result.
Asking again will not tell you anything new. Try something different, or
answer with what you have and say what is missing."""

STALE_NOTE = """

NOTE FROM PRAIX
Almost nothing in this result is new: you can already see the rest of it
in earlier results. If you are not getting closer to an answer, try a
different way, or answer with what you have and say what is missing."""

SUMMARY_NOTE = """

NOTE FROM PRAIX
To make room, the program removed steps 1 to {last} of this task. The notes
below were written from the full record of those steps, just before they
were removed. Treat them as your record of what happened.

{notes}

{pinned}"""

SWITCHED_OFF = (
    "Praix did not run {name}. It has failed {count} times in a row in this "
    "task, each time with a problem that usually passes, and the problem "
    "has not passed. {name} is switched off for the rest of this task. Use "
    "another tool, or answer with what you have and say what is missing."
)

TIGHT_NOTE = """

NOTE FROM PRAIX
Before this note, the next request was about {size:,} tokens, {share:.0%} of the
{limit:,} this run may send in one request. All of it is sent again on
every step. Ask only for what you still need, in small parts, and move
toward your answer."""

STOPPED = {
    "no reply": (
        "I stopped at step {number} because the model could not be "
        "reached ({problem}). I did not reach an answer."
    ),
    "full": (
        "I stopped because the next request would have been about "
        "{size:,} tokens, more than the {room:,} this run may send at "
        "once. I did not reach an answer."
    ),
    "repeating": (
        "I stopped after {count} steps because I kept making the "
        "same request and getting the same result. I did not reach "
        "an answer."
    ),
    "failing": (
        "I stopped after {count} steps because the last {failures} "
        "all failed. I did not reach an answer."
    ),
    "stalled": (
        "I stopped after {count} steps because my last {stalls} "
        "results showed nothing I had not already seen. I did not "
        "reach an answer."
    ),
    "time": (
        "I stopped after {count} steps because another step would not "
        "have fitted in the {seconds:.0f} seconds this task may take. "
        "It had run for {elapsed:.0f}. I did not reach an answer."
    ),
    "tokens": (
        "I stopped after {count} steps because another step would not "
        "have fitted in the {tokens:,} tokens this task may use. It "
        "had used {spent:,}. I did not reach an answer."
    ),
    "steps": (
        "I stopped after {count} steps without reaching an answer."
    ),
}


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
            self.showing = not opening.startswith(
                ("{", "`")
            )

            if self.showing:
                print(
                    f"{self.label:<6} > ",
                    end="",
                    flush=True,
                )

            fragment = opening

        if self.showing:
            print(
                fragment,
                end="",
                flush=True,
            )

    def close(self):
        """End the line if we started one."""

        if self.showing:
            print(flush=True)


class Agent:
    """A model, a set of tools, and the loop that runs between them."""

    def __init__(
        self,
        client=None,
        tools=None,
        system=None,
        max_steps=None,
        trace=False,
        stream=False,
        context_limit=CONTEXT_BUDGET,
        compact=True,
        limits=None,
        clock=time.monotonic,
    ):
        self.tools = (
            available_tools()
            if tools is None
            else tools
        )

        self.system = system
        self.chat = Conversation(
            client=client,
            system=system,
        )

        limits = limits or Limits()

        if max_steps is not None:
            limits = replace(
                limits,
                steps=max_steps,
            )

        self.control = Controller(
            limits,
            clock,
        )

        self.trace = trace
        self.stream = stream
        self.budget = TokenBudget(
            context_limit
        )
        self.compact = compact

        retry = getattr(
            self.chat.client,
            "retry",
            None,
        )

        if retry is not None:
            retry.report = self.retrying

    def run(self, task):
        """Work on one task until it is done, or a limit says to stop."""

        self.steps = []
        self.warned = False
        self.full = None
        self.task = task
        self.start = len(self.chat.turns)
        self.notes = ""
        self.folded = 0
        self.breaker = Breaker()
        self.control.start()

        if self.system is None:
            self.chat.system = build_prompt(
                self.tools
            )

        message = task

        for number in range(
            1,
            self.control.limits.steps + 1,
        ):
            size = self.next_size(
                message + LAST_STEP
            )

            why = self.control.last_step(
                self.steps,
                number,
                size,
            )

            final = why is not None

            if final:
                message += LAST_STEP

            message = self.check_room(
                message,
                final,
            )

            if message is None:
                return self.end(
                    "gave up",
                    "full",
                )

            halt = self.control.must_stop(
                self.steps,
                self.next_size(message),
            )

            if halt:
                self._say(
                    "halt",
                    "no room for another step: "
                    f"{WHY[halt]}",
                )

                return self.end(
                    "gave up",
                    halt,
                )

            if final:
                self._say(
                    "last",
                    "this step is the last: "
                    f"{WHY[why]}",
                )

            self._step(number)

            step = Step(number)
            self.steps.append(step)

            started = self.control.clock()
            message = self.take_step(
                step,
                message,
            )
            step.seconds = (
                self.control.clock()
                - started
            )

            if step.kind == "answer":
                status = (
                    "cut short"
                    if final
                    else "done"
                )

                return self.end(
                    status,
                    why,
                    step.reply,
                )

            if step.kind == "no reply":
                return self.end(
                    "gave up",
                    "no reply",
                )

            if final:
                return self.end(
                    "gave up",
                    why,
                )

    def fold_middle(self):
        """Replace this run's older steps with notes.

        Return the last step covered by the notes, or zero when folding was
        not worth a model call.
        """

        earlier, middle, tail = split(
            self.chat.turns,
            self.start,
        )

        last = (
            len(self.steps)
            - KEEP_STEPS
            - 1
        )

        size = self.budget.estimate(
            characters(middle)
        )

        if (
            last <= self.folded
            or size < FOLD_FROM
        ):
            return 0

        record = transcript(
            self.task,
            self.notes,
            self.steps[self.folded:last],
        )

        try:
            notes = summarize(
                self.chat.client,
                record,
            )
        except Exception as problem:
            self._say(
                "shrink",
                "no summary: "
                f"{type(problem).__name__}: "
                f"{problem}",
            )
            return 0

        note = SUMMARY_NOTE.format(
            last=last,
            notes=notes,
            pinned=pinned(self.steps),
        )

        self.chat.turns = (
            earlier
            + [
                user_turn(
                    self.task
                    + note.rstrip()
                )
            ]
            + tail
        )

        self.notes = notes
        self.folded = last

        return last

    def next_size(self, message):
        """Estimate how many tokens the request would use if sent now."""

        return self.budget.estimate(
            request_chars(
                self.chat,
                message,
            )
        )

    def make_room(self, message):
        """Shrink history: clear old results, then summarize if needed."""

        before = self.next_size(message)

        self.chat.turns = clear_old_results(
            self.chat.turns
        )

        size = self.next_size(message)

        if size < before:
            self._say(
                "shrink",
                "cleared old results: "
                f"about {before:,} -> "
                f"{size:,} tokens",
            )

        if self.budget.verdict(size) != "ok":
            last = self.fold_middle()

            if last:
                after = self.next_size(
                    message
                )

                self._say(
                    "shrink",
                    f"summarized steps 1 to {last}: "
                    f"about {size:,} -> "
                    f"{after:,} tokens",
                )

                size = after

        return size

    def check_room(self, message, final):
        """Measure the next request before sending it.

        Return None when the request will not fit.
        """

        size = self.next_size(message)

        if (
            self.compact
            and self.budget.verdict(size)
            != "ok"
        ):
            size = self.make_room(
                message
            )

        verdict = self.budget.verdict(
            size
        )

        if verdict == "full":
            self.full = size

            self._say(
                "full",
                "the next request would be "
                f"about {size:,} tokens",
            )

            return None

        if (
            verdict == "tight"
            and not self.warned
            and not final
        ):
            limit = self.budget.limit

            note = TIGHT_NOTE.format(
                size=size,
                share=size / limit,
                limit=limit,
            )

            message += note

            size = self.budget.estimate(
                request_chars(
                    self.chat,
                    message,
                )
            )

            if (
                self.budget.verdict(size)
                == "full"
            ):
                self.full = size

                self._say(
                    "full",
                    "the next request would be "
                    f"about {size:,} tokens",
                )

                return None

            self.warned = True

            self._say(
                "tight",
                f"about {size:,} of "
                f"{limit:,} tokens",
            )

        return message

    def take_step(self, step, message):
        """Think once, act on the reply, and return the next message."""

        sent = request_chars(
            self.chat,
            message,
        )

        try:
            step.reply = self.think(
                message
            )
        except Exception as problem:
            step.kind = "no reply"
            step.problem = problem
            step.outcome = describe(
                problem
            )

            self._say(
                "failed",
                step.outcome,
            )

            return None

        usage = self.chat.last_usage or {}

        step.tokens = usage.get(
            "promptTokenCount",
            0,
        )

        step.written = (
            usage.get(
                "candidatesTokenCount",
                0,
            )
            + usage.get(
                "thoughtsTokenCount",
                0,
            )
        )

        self.budget.learn(
            sent,
            step.tokens,
        )

        try:
            step.call = parse_tool_call(
                step.reply,
                self.tools,
            )
        except ToolCallError as problem:
            self._say(
                "error",
                problem,
            )

            step.kind = "error"
            step.problem = problem
            step.outcome = str(problem)

            return observation(
                step.outcome
            )

        if step.call is None:
            step.kind = "answer"
            return None

        step.kind = "tool"

        step.outcome, step.problem = self.act(
            step.call
        )

        self._say(
            "ran",
            step.outcome,
        )

        step.stale = (
            step.problem is None
            and not self.brings_news(step)
        )

        note = self.check_repeat(
            step
        )

        if (
            step.stale
            and not note
        ):
            self._say(
                "stale",
                "almost nothing new in this result",
            )
            note = STALE_NOTE

        return observation(
            step.outcome + note
        )

    def can_see(self, outcome):
        """True while a result is still in the history, whole."""

        whole = observation(outcome)

        return any(
            text_of(turn).startswith(
                whole
            )
            for turn in self.chat.turns
        )

    def brings_news(self, step):
        """True when a result shows something the model cannot already see."""

        seen = set()

        for earlier in self.steps[:-1]:
            if (
                earlier.outcome
                and self.can_see(
                    earlier.outcome
                )
            ):
                seen |= line_keys(
                    earlier.outcome
                )

        return is_news(
            step.outcome,
            seen,
        )

    def check_repeat(self, step):
        """Notice a request already made, which came back the same way."""

        for earlier in self.steps[:-1]:
            if (
                earlier.call == step.call
                and earlier.outcome == step.outcome
                and self.can_see(
                    earlier.outcome
                )
            ):
                step.kind = "repeat"

                self._say(
                    "repeat",
                    "same request and result "
                    f"as step {earlier.number}",
                )

                return REPEAT_NOTE.format(
                    number=earlier.number
                )

        return ""

    def end(
        self,
        status,
        reason=None,
        answer=None,
    ):
        """Record how the run ended and return what the person will read."""

        self.ending = Ending(
            status,
            reason,
            len(self.steps),
            self.control.elapsed(),
            spent(self.steps),
        )

        if answer is None:
            return self.stopped()

        return answer

    def stopped(self):
        """Return the honest sentence for a run that ended without an answer."""

        limits = self.control.limits
        ending = self.ending

        last = (
            self.steps[-1]
            if self.steps
            else None
        )

        sentence = STOPPED[
            ending.reason
        ].format(
            number=(
                last.number
                if last
                else 0
            ),
            problem=(
                last.outcome
                if last
                else ""
            ),
            size=self.full or 0,
            room=self.budget.limit,
            count=len(self.steps),
            failures=limits.failures,
            stalls=limits.stalls,
            seconds=limits.seconds,
            elapsed=ending.seconds,
            tokens=limits.tokens,
            spent=ending.tokens,
        )

        return (
            sentence
            + self.what_changed()
        )

    def what_changed(self):
        """Return lines naming anything the run may have changed."""

        lines = changes(
            self.steps
        )

        if not lines:
            return ""

        return (
            "\n\n"
            + "\n".join(lines)
        )

    def think(self, message):
        """Make one model call, either silently or as a visible stream."""

        if not self.stream:
            reply = self.chat.send(
                message
            )

            self._say(
                "praix",
                reply,
            )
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
                self._say(
                    "praix",
                    reply,
                )

        if self.chat.last_finish != "STOP":
            reason = (
                self.chat.last_finish
                or "no finish reason"
            )

            self._say(
                "cut",
                "generation stopped: "
                f"{reason}",
            )

        return reply

    def retrying(
        self,
        problem,
        retry,
        pause,
    ):
        """Say in the trace that a model call will be tried again."""

        self._say(
            "retry",
            f"{describe(problem)}\n"
            f"waiting {pause:.1f}s "
            f"before retry {retry}",
        )

    def act(self, call):
        """Run one tool call and return its outcome and possible failure."""

        if self.breaker.tripped(
            call.name
        ):
            problem = ToolCallError(
                SWITCHED_OFF.format(
                    name=call.name,
                    count=self.breaker.limit,
                )
            )

            return (
                str(problem),
                problem,
            )

        try:
            result = self.tools.run(
                call
            )
        except ToolCallError as problem:
            failure = problem
            text = str(problem)
        except Exception as problem:
            failure = problem
            text = (
                f"{call.name} failed with "
                f"{describe(problem)}\n"
                f"{advice(problem)}"
            )
        else:
            self.breaker.worked(
                call.name
            )

            return (
                f"{call.name} returned:\n"
                f"{result}",
                None,
            )

        if temporary(failure):
            self.breaker.failed(
                call.name
            )

        return (
            text,
            failure,
        )

    def _step(self, number):
        if self.trace:
            print(
                f"\nstep {number}"
            )

    def _say(self, label, text):
        """Print one traced line, or block of lines, with a label."""

        if not self.trace:
            return

        lines = (
            str(text).splitlines()
            or [""]
        )

        print(
            f"{label:<6} > {lines[0]}"
        )

        for line in lines[1:]:
            print(
                f"{'':<6} > {line}"
            )