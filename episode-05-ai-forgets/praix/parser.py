"""Turning the model's text into a tool request we can trust."""

import json
from dataclasses import dataclass


@dataclass
class ToolCall:
    """One request from the model: a tool name and its arguments."""

    name: str
    args: dict


class ToolCallError(Exception):
    """The reply asked for a tool, but asked wrongly.

    The message is written for the model to read, not for a log file.
    """

    temporary = False


def find_json_object(text):
    """Return the first complete JSON object in text, or None."""
    decoder = json.JSONDecoder()

    for index, character in enumerate(text):
        if character != "{":
            continue

        try:
            value, _end = decoder.raw_decode(
                text,
                index,
            )
        except ValueError:
            continue

        return value

    return None


def check_arguments(
    name,
    args,
    tools,
):
    """Compare a request against what the tool accepts."""
    tool = tools.get(name)

    missing = sorted(
        tool.required - set(args)
    )

    if missing:
        raise ToolCallError(
            f"The {name} tool needs an argument called "
            f"{missing[0]!r}. You sent {sorted(args)}. "
            "Send the request again with the right "
            "argument names."
        )

    extra = sorted(
        set(args) - set(tool.parameters)
    )

    if extra:
        raise ToolCallError(
            f"The {name} tool does not take an argument "
            f"called {extra[0]!r}. It takes "
            f"{tool.signature}. Send the request again."
        )

    for argument, value in args.items():
        expected = tool.parameters[argument]

        if type(value) is not expected:
            got = type(value).__name__

            raise ToolCallError(
                f"The {argument!r} argument of {name} "
                f"has to be written as "
                f"{expected.__name__}, and you sent "
                f"{got}. Send the request again."
            )


def parse_tool_call(
    text,
    tools,
):
    """Read a model reply.

    Return a checked ToolCall, return None for an ordinary answer,
    or raise ToolCallError for an unusable request.
    """
    data = find_json_object(text)

    if (
        data is None
        or not isinstance(data, dict)
        or "tool" not in data
    ):
        return None

    name = data["tool"]

    if (
        not isinstance(name, str)
        or not name.strip()
    ):
        raise ToolCallError(
            'The "tool" field has to be the name of a '
            "tool, written as text. Send the request "
            "again."
        )

    name = name.strip()
    args = data.get("args", {})

    if not isinstance(args, dict):
        raise ToolCallError(
            f'The "args" field for {name} has to be an '
            "object mapping argument names to values, "
            'like {"expression": "2 + 2"}. Send the '
            "request again."
        )

    check_arguments(
        name,
        args,
        tools,
    )

    return ToolCall(
        name,
        args,
    )