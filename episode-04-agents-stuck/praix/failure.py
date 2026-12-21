"""Failures: which ones may pass, how long to wait, and when to stop asking."""

import email.utils
import http.client
import random
import time
import urllib.error
from datetime import datetime, timezone


TRY_AGAIN = {408, 429, 500, 502, 503, 504}

RETRIES = 3
FIRST_WAIT = 1.0
LONGEST_WAIT = 30.0
PATIENCE = 60.0
BREAK_AFTER = 3


def temporary(problem):
    """True for a failure that may not happen again if we wait and retry."""
    if isinstance(problem, urllib.error.HTTPError):
        return problem.code in TRY_AGAIN

    if isinstance(problem, urllib.error.URLError):
        return True

    if isinstance(
        problem,
        (
            TimeoutError,
            ConnectionError,
            http.client.IncompleteRead,
        ),
    ):
        return True

    return getattr(problem, "temporary", False)


def describe(problem):
    """One line naming a failure: its type, and what it said."""
    return (
        f"{type(problem).__name__}: "
        f"{str(problem) or 'no details'}"
    )


def advice(problem):
    """What a model should do about a failure, in one sentence."""
    if temporary(problem):
        return (
            "This kind of failure often passes. You may send the same "
            "request once more, or get what you need another way."
        )

    return (
        "Sending the same request again will fail the same way. Change "
        "the request, use another tool, or answer with what you have."
    )


def retry_after(value, now=None):
    """Read a Retry-After header: a number of seconds, or a date."""
    if not value:
        return None

    value = value.strip()

    if value.isdigit():
        return float(value)

    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None

    if when is None:
        return None

    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)

    now = now or datetime.now(timezone.utc)

    return max(
        0.0,
        (when - now).total_seconds(),
    )


def asked_wait(problem):
    """Seconds the server asked us to wait, or None if it did not say."""
    wait = getattr(problem, "wait", None)

    if wait is not None:
        return wait

    headers = getattr(problem, "headers", None)

    return retry_after(
        headers.get("Retry-After") if headers else None
    )


class Retry:
    """Run an action, retrying failures that may pass."""

    def __init__(
        self,
        retries=RETRIES,
        first=FIRST_WAIT,
        longest=LONGEST_WAIT,
        patience=PATIENCE,
        sleep=time.sleep,
        chance=random.random,
    ):
        self.retries = retries
        self.first = first
        self.longest = longest
        self.patience = patience
        self.sleep = sleep
        self.chance = chance
        self.report = None

    def wait(self, retry):
        """Choose a random wait below an exponentially growing ceiling."""
        cap = min(
            self.longest,
            self.first * 2 ** (retry - 1),
        )
        return cap * self.chance()

    def call(self, action):
        """Return action(), retrying temporary failures within the limits."""
        waited = 0.0
        retry = 0

        while True:
            try:
                return action()
            except Exception as problem:
                retry += 1

                if (
                    not temporary(problem)
                    or retry > self.retries
                ):
                    raise

                pause = asked_wait(problem)

                if pause is None:
                    pause = self.wait(retry)

                if waited + pause > self.patience:
                    raise

                if self.report is not None:
                    self.report(
                        problem,
                        retry,
                        pause,
                    )

                self.sleep(pause)
                waited += pause


class Breaker:
    """Count each tool's temporary failures and switch it off."""

    def __init__(self, limit=BREAK_AFTER):
        self.limit = limit
        self.failures = {}

    def tripped(self, name):
        """True once this tool has failed `limit` times in a row."""
        return self.failures.get(name, 0) >= self.limit

    def failed(self, name):
        """Record one temporary failure for a tool."""
        self.failures[name] = (
            self.failures.get(name, 0) + 1
        )

    def worked(self, name):
        """Forget a tool's earlier failures after it works."""
        self.failures.pop(name, None)
