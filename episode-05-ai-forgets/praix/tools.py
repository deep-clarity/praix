"""The tools Praix can ask us to run."""
import ast
import operator
from datetime import datetime

from .config import search_key
from .files import list_dir, read_file, search_files, write_file
from .registry import ToolRegistry
from .shell import run_shell
from .web import http_fetch, web_search


REGISTRY = ToolRegistry()


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _evaluate(node):
    """Work out the value of one node of a parsed expression."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if (
        isinstance(node, ast.Constant)
        and type(node.value) in (int, float)
    ):
        return node.value

    if (
        isinstance(node, ast.BinOp)
        and type(node.op) in _BINARY
    ):
        return _BINARY[type(node.op)](
            _evaluate(node.left),
            _evaluate(node.right),
        )

    if (
        isinstance(node, ast.UnaryOp)
        and type(node.op) in _UNARY
    ):
        return _UNARY[type(node.op)](
            _evaluate(node.operand)
        )

    raise ValueError(
        "this expression uses something the calculator won't run"
    )


@REGISTRY.tool
def calculator(expression: str) -> str:
    """Work out one arithmetic expression and return the result.

    expression: the arithmetic to work out, written as text, using only
    numbers, parentheses, and + - * / // % **
    """
    tree = ast.parse(expression, mode="eval")
    return str(_evaluate(tree))


@REGISTRY.tool
def current_time() -> str:
    """Give the date and time right now, on the computer running Praix.

    Takes no arguments.
    """
    return datetime.now().strftime(
        "%A %d %B %Y, %H:%M"
    )


@REGISTRY.tool
def word_count(
    text: str,
    unique: bool = False,
) -> str:
    """Count whitespace-separated words in a piece of text.

    text:   the text to count; punctuation stays attached to each word
    unique: when true, count distinct words after converting them to lowercase
    """
    words = text.split()

    if unique:
        words = set(
            word.lower()
            for word in words
        )

    return str(len(words))


@REGISTRY.tool
def plan(steps: str) -> str:
    """Write down how you will do a task that needs several tools.

    steps: the steps you intend to take, one per line, in order; send a new
           plan whenever something you learn changes it
    """
    count = sum(
        1
        for line in steps.splitlines()
        if line.strip()
    )
    return (
        f"Plan noted: {count} steps. "
        "Carry on with the next one."
    )


# These tools live in their own modules so each module can be read on its own.
# They are ordinary functions, so registering them is one call each.
for _function in (
    http_fetch,
    list_dir,
    read_file,
    run_shell,
    search_files,
    web_search,
    write_file,
):
    REGISTRY.tool(_function)


def available_tools():
    """Every registered tool configured for use on this computer."""
    if search_key():
        return REGISTRY
    return REGISTRY.without("web_search")