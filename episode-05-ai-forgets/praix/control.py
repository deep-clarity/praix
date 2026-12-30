"""When a run should stop: every run-wide limit, kept in one place."""

import time
from dataclasses import dataclass


MAX_STEPS = 12          # model calls in one task, at most
MAX_SECONDS = 300.0     # five minutes for one task, start to finish
MAX_TOKENS = 200_000    # every token sent and written in one task
REPEAT_LIMIT = 2        # exact repeats before the next step is the last
STALL_LIMIT = 3         # results in a row that showed nothing new
FAILURE_LIMIT = 4       # failed steps in a row before the last step is called
NOVELTY = 0.1           # the share of a result's lines that must be new


@dataclass
class Limits:
    """The most one task may take. Change any of them for one task."""

    steps: int = MAX_STEPS
    seconds: float = MAX_SECONDS
    tokens: int = MAX_TOKENS
    repeats: int = REPEAT_LIMIT
    stalls: int = STALL_LIMIT
    failures: int = FAILURE_LIMIT


def spent(steps):
    """Every token this run has sent and had written back so far."""

    return sum(step.tokens + step.written for step in steps)


def slowest(steps):
    """The longest any step of this run has taken, in seconds."""

    return max((step.seconds for step in steps), default=0.0)


def longest_reply(steps):
    """The most tokens the model has written back in one step of this run."""

    return max((step.written for step in steps), default=0)


def repeating(steps, limit):
    """True once the run has made `limit` exact repeats."""

    return sum(step.kind == "repeat" for step in steps) >= limit


def failing(steps, limit):
    """True once the newest `limit` steps all went wrong."""

    newest = steps[-limit:]
    return (
        len(newest) == limit
        and all(step.problem is not None for step in newest)
    )


def line_keys(text):
    """Each line of a text that has letters or digits, reduced to just those."""

    keys = (
        "".join(
            character
            for character in line.lower()
            if character.isalnum()
        )
        for line in text.splitlines()
    )
    return {key for key in keys if key}


def is_news(outcome, seen):
    """True when enough of a result's lines are ones the model has not seen."""

    lines = line_keys(outcome)
    new = lines - seen
    return bool(new) and len(new) >= NOVELTY * len(lines)


def stalled(steps, limit):
    """True once the newest `limit` results all showed nothing new."""

    newest = steps[-limit:]
    return (
        len(newest) == limit
        and all(step.stale for step in newest)
    )


class Controller:
    """Watch one run against its limits, and say when it should end."""

    def __init__(self, limits=None, clock=time.monotonic):
        self.limits = limits or Limits()
        self.clock = clock
        self.started = self.clock()

    def start(self):
        """Start timing a new run."""

        self.started = self.clock()

    def elapsed(self):
        """Return the seconds used by the current run."""

        return self.clock() - self.started

    def last_step(self, steps, number, size):
        """Return why this should be the last step, or None to carry on.

        `size` is approximately how many tokens the step's request will use.
        """

        limits = self.limits

        if repeating(steps, limits.repeats):
            return "repeating"

        if failing(steps, limits.failures):
            return "failing"

        if stalled(steps, limits.stalls):
            return "stalled"

        if self.elapsed() + 2 * slowest(steps) > limits.seconds:
            return "time"

        step = size + longest_reply(steps)
        if spent(steps) + 2 * step > limits.tokens:
            return "tokens"

        if number >= limits.steps:
            return "steps"

        return None

    def must_stop(self, steps, size):
        """Return why the next step may not start, or None if it can."""

        if self.elapsed() + slowest(steps) > self.limits.seconds:
            return "time"

        if (
            spent(steps)
            + size
            + longest_reply(steps)
            > self.limits.tokens
        ):
            return "tokens"

        return None


WHY = {
    "steps": "it reached its step limit",
    "time": "it was running out of time",
    "tokens": "it was running out of tokens",
    "repeating": "it kept repeating a request",
    "stalled": "its results stopped showing anything new",
    "failing": "its steps kept failing",
    "full": "its next request was too large to send",
    "no reply": "the model could not be reached",
}


@dataclass
class Ending:
    """How a run ended, written as data a program can read."""

    status: str
    reason: str = None
    steps: int = 0
    seconds: float = 0.0
    tokens: int = 0

    def __str__(self):
        why = f" because {WHY[self.reason]}" if self.reason else ""
        unit = "step" if self.steps == 1 else "steps"

        return (
            f"{self.status}{why}: {self.steps} {unit}, "
            f"{self.seconds:.1f}s, {self.tokens:,} tokens"
        )
