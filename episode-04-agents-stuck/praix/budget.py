"""How big a request is, how big it may grow, and where its tokens went."""

import math

from .trace import shorten


CHARS_PER_TOKEN = 4.0    # Google's rule of thumb, until a real count arrives
CONTEXT_BUDGET = 32_000  # the largest estimated request Praix will send
TIGHT_AT = 0.75          # the share of the budget that earns a warning


def characters(contents, system=None):
    """Every character of text in a request: the system prompt and each turn."""
    total = len(system or "")
    for turn in contents:
        for part in turn.get("parts", []):
            total += len(part.get("text", ""))
    return total


def request_chars(chat, message):
    """The characters in the request that sending message would make."""
    return characters(chat.turns, chat.system) + len(message)


class TokenBudget:
    """Estimate a request's size, learn from real counts, and judge the room."""

    def __init__(
        self,
        limit=CONTEXT_BUDGET,
        tight_at=TIGHT_AT,
        chars_per_token=CHARS_PER_TOKEN,
    ):
        self.limit = limit
        self.tight_at = tight_at
        self.chars_per_token = chars_per_token
        self.calibrated = False

    def estimate(self, chars):
        """About how many tokens this many characters will be. Rounds up."""
        return math.ceil(chars / self.chars_per_token)

    def learn(self, chars, tokens):
        """Correct the ratio from a request whose real size we now know."""
        if chars > 0 and tokens > 0:
            self.chars_per_token = chars / tokens
            self.calibrated = True

    def verdict(self, tokens):
        """'ok', 'tight' once the warning line is reached, 'full' past the limit."""
        if tokens > self.limit:
            return "full"
        if tokens >= self.limit * self.tight_at:
            return "tight"
        return "ok"


def kind_of(role, text):
    """Which row of the breakdown one turn belongs in."""
    if role == "model":
        return "model replies"
    if not text.startswith("OBSERVATION\n"):
        return "task"

    lines = text.splitlines()
    first = lines[1] if len(lines) > 1 else ""

    if first.endswith(" returned:"):
        return "result: " + first[:-len(" returned:")]

    return "errors and refusals"


def breakdown(chat, budget):
    """Where the conversation's tokens are, by kind, largest first."""
    sizes = {}

    if chat.system:
        sizes["system prompt"] = len(chat.system)

    for turn in chat.turns:
        text = "".join(
            part.get("text", "")
            for part in turn["parts"]
        )
        label = kind_of(turn["role"], text)
        sizes[label] = sizes.get(label, 0) + len(text)

    rows = [
        (label, budget.estimate(chars))
        for label, chars in sizes.items()
    ]

    return sorted(
        rows,
        key=lambda row: row[1],
        reverse=True,
    )


def show_breakdown(rows, width=24):
    """Print the breakdown as a small table, with a bar for each share."""
    total = sum(tokens for _, tokens in rows)

    print(f"{'where the context went':<{width}}   about  share")

    for label, tokens in rows:
        share = tokens / total if total else 0
        bar = "#" * round(share * 20)
        print(
            f"{shorten(label, width):<{width}} "
            f"{tokens:>7,}  {share:>5.0%}  {bar}"
        )

    print(f"{'in all':<{width}} {total:>7,}")


if __name__ == "__main__":
    from .model import ModelClient

    client = ModelClient()
    takes, writes = client.limits()

    print(
        f"{client.model} reads up to {takes:,} tokens "
        f"and writes up to {writes:,}."
    )
    print(
        "Praix's estimated-input budget is "
        f"{CONTEXT_BUDGET:,} tokens per request."
    )
