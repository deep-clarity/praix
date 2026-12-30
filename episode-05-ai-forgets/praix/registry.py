"""A home for tools, and the machinery that reads them."""
import inspect
import textwrap
import typing
from dataclasses import dataclass
from typing import Callable

from .parser import ToolCallError


# The Python argument types this registry currently supports.
ALLOWED_TYPES = (str, int, float, bool)


@dataclass
class Tool:
    """One tool: what it's called, what it takes, and what to run."""

    name: str
    description: str
    parameters: dict
    defaults: dict
    function: Callable

    @property
    def required(self):
        """The arguments the model has to send."""
        return frozenset(self.parameters) - set(self.defaults)

    @classmethod
    def from_function(cls, function):
        """Read a plain Python function and work out what kind of tool it is."""
        name = function.__name__
        description = inspect.getdoc(function)
        if not description:
            raise ValueError(
                f"the {name} tool needs a docstring, because the model reads it"
            )

        hints = typing.get_type_hints(function)
        parameters = {}
        defaults = {}

        for argument, details in inspect.signature(function).parameters.items():
            if details.kind is details.POSITIONAL_ONLY:
                raise ValueError(
                    f"the {argument!r} argument of {name} is positional-only; "
                    "tools must accept named arguments"
                )
            if details.kind in (
                details.VAR_POSITIONAL,
                details.VAR_KEYWORD,
            ):
                raise ValueError(
                    f"the {name} tool can't use *args or **kwargs; "
                    "the model sends named arguments only"
                )
            if argument not in hints:
                raise ValueError(
                    f"the {argument!r} argument of {name} needs a type hint, "
                    "so we can check what the model sends"
                )
            if hints[argument] not in ALLOWED_TYPES:
                allowed = ", ".join(
                    kind.__name__ for kind in ALLOWED_TYPES
                )
                raise ValueError(
                    f"the {argument!r} argument of {name} is typed "
                    f"{hints[argument]!r}; a tool argument has to be "
                    f"one of: {allowed}"
                )
            parameters[argument] = hints[argument]
            if details.default is not details.empty:
                defaults[argument] = details.default

        return cls(
            name,
            description,
            parameters,
            defaults,
            function,
        )

    @property
    def signature(self):
        """The tool written the way a Python programmer would read it."""
        parts = []
        for argument, kind in self.parameters.items():
            part = f"{argument}: {kind.__name__}"
            if argument in self.defaults:
                part += f" = {self.defaults[argument]!r}"
            parts.append(part)
        return f"{self.name}({', '.join(parts)})"


class ToolRegistry:
    """Every tool the agent may be asked to run."""

    def __init__(self):
        self._tools = {}

    def tool(self, function):
        """Register a function as a tool. Meant to be used as a decorator."""
        described = Tool.from_function(function)
        if described.name in self._tools:
            raise ValueError(
                f"there is already a tool called {described.name!r}"
            )
        self._tools[described.name] = described
        return function

    def __contains__(self, name):
        return name in self._tools

    def __len__(self):
        return len(self._tools)

    def names(self):
        """Every registered tool name, in alphabetical order."""
        return sorted(self._tools)

    def without(self, *names):
        """A new registry holding every tool here except the ones named."""
        smaller = ToolRegistry()
        for name in self.names():
            if name not in names:
                smaller._tools[name] = self._tools[name]
        return smaller

    def get(self, name):
        """The Tool registered under a name, or a message the model can read."""
        if name not in self._tools:
            known = ", ".join(self.names())
            raise ToolCallError(
                f"There is no tool called {name!r}. "
                f"The tools you can use are: {known}. "
                "Use one of those, or answer without a tool."
            )
        return self._tools[name]

    def run(self, call):
        """Run one checked tool call and hand back what the tool returned."""
        return self.get(call.name).function(**call.args)

    def describe(self):
        """The block of text that tells the model what it can ask for."""
        blocks = []
        for name in self.names():
            tool = self._tools[name]
            blocks.append(
                f"  {tool.signature}\n"
                f"{textwrap.indent(tool.description, '      ')}"
            )
        return "\n\n".join(blocks)
