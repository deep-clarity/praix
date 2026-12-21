"""Tools that touch the filesystem, and the fence they work inside."""
from pathlib import Path

from .parser import ToolCallError

# The one folder Praix may look at. Everything else is off the map.
ROOT = Path.cwd().resolve()

MAX_LINES = 300      # how much of a file one read hands back
MAX_ENTRIES = 200    # how many names one listing hands back
MAX_MATCHES = 50     # how many search hits one search hands back
SNIPPET = 160        # how much of a matching line we show


class FileToolError(ToolCallError):
    """A file operation that cannot be done, said in words the model can act on."""


def safe_path(path):
    """Turn a path from the model into a real path inside ROOT, or refuse it."""
    target = (ROOT / path).resolve()
    if target != ROOT and ROOT not in target.parents:
        raise FileToolError(
            f"The path {path!r} is outside the folder Praix is working in. "
            "Send a path relative to that folder, with no leading '/' and no '..'."
        )
    return target


def display(target):
    """The path as the model should see it: relative, short, no home folder in it."""
    if target == ROOT:
        return "."
    return str(target.relative_to(ROOT))


def read_file(path: str, start_line: int = 1) -> str:
    """Read a text file and return its lines, numbered.

    path:       the file to read, relative to the folder Praix is working in
    start_line: the line to start from, counting from 1; use this to read on
                past the end of a long file
    """
    target = safe_path(path)
    if target.is_dir():
        raise FileToolError(
            f"{path!r} is a folder, not a file. Use list_dir to see what is in it."
        )
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileToolError(
            f"There is no file at {path!r}. Use list_dir to see what is there."
        ) from None
    except UnicodeDecodeError:
        raise FileToolError(
            f"{path!r} is not a text file, so there is nothing here to read."
        ) from None

    lines = text.splitlines()
    if not lines:
        return f"{display(target)} is empty."
    if start_line < 1:
        start_line = 1
    if start_line > len(lines):
        raise FileToolError(
            f"{path!r} has {len(lines)} lines, so line {start_line} does not exist."
        )

    window = lines[start_line - 1:start_line - 1 + MAX_LINES]
    numbered = [
        f"{start_line + offset:>6}  {line}"
        for offset, line in enumerate(window)
    ]
    shown = "\n".join(numbered)

    last = start_line + len(window) - 1
    if last < len(lines):
        shown += (
            f"\n\n[{display(target)} has {len(lines)} lines. "
            f"Lines {start_line} to {last} are shown. "
            f"Call read_file again with start_line {last + 1} to read on.]"
        )
    return shown


def write_file(path: str, content: str) -> str:
    """Write text to a file, replacing whatever was there before.

    path:    the file to write, relative to the folder Praix is working in;
             any folders in the path that do not exist yet are created
    content: the complete new contents of the file
    """
    target = safe_path(path)
    if target.is_dir():
        raise FileToolError(
            f"{path!r} is a folder, so it cannot be written to as a file."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    replaced = target.exists()
    target.write_text(content, encoding="utf-8")

    verb = "Replaced" if replaced else "Wrote"
    lines = len(content.splitlines())
    return f"{verb} {display(target)}: {lines} lines, {len(content)} characters."


def list_dir(path: str = ".") -> str:
    """List the folders and files in one folder.

    path: the folder to list, relative to the folder Praix is working in;
          leave it out to list that folder itself
    """
    target = safe_path(path)
    if not target.exists():
        raise FileToolError(f"There is no folder at {path!r}.")
    if not target.is_dir():
        raise FileToolError(
            f"{path!r} is a file, not a folder. Use read_file to read it."
        )

    entries = []
    for entry in target.iterdir():
        if entry.name.startswith("."):
            continue
        try:
            actual = safe_path(entry.relative_to(ROOT))
            is_dir = actual.is_dir()
            size = None if is_dir else actual.stat().st_size
        except (FileToolError, OSError, RuntimeError):
            continue
        entries.append((is_dir, entry.name, size))

    entries.sort(key=lambda item: (not item[0], item[1]))
    rows = [
        f"{name}/" if is_dir else f"{name}  ({size} bytes)"
        for is_dir, name, size in entries
    ]

    if not rows:
        return f"{display(target)} is empty."
    if len(rows) > MAX_ENTRIES:
        hidden = len(rows) - MAX_ENTRIES
        rows = rows[:MAX_ENTRIES] + [
            f"[and {hidden} more, not shown]"
        ]
    return "\n".join([f"{display(target)}:"] + rows)


def search_files(text: str, path: str = ".") -> str:
    """Find every line of every text file that contains a piece of text.

    text: the exact text to look for; capitalisation is ignored
    path: the folder to search in, relative to the folder Praix is working in
    """
    root = safe_path(path)
    if not root.is_dir():
        raise FileToolError(
            f"{path!r} is not a folder, so there is nothing to search."
        )

    needle = text.lower()
    hits = []
    capped = False

    for candidate in sorted(root.rglob("*")):
        relative = candidate.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        try:
            actual = safe_path(candidate.relative_to(ROOT))
            if not actual.is_file():
                continue
            content = actual.read_text(encoding="utf-8")
        except (
            FileToolError,
            UnicodeDecodeError,
            OSError,
            RuntimeError,
        ):
            continue

        for number, line in enumerate(content.splitlines(), start=1):
            if needle in line.lower():
                hits.append(
                    f"{display(candidate)}:{number}: "
                    f"{line.strip()[:SNIPPET]}"
                )
                if len(hits) == MAX_MATCHES:
                    capped = True
                    break
        if capped:
            break

    if not hits:
        return f"No line under {display(root)} contains {text!r}."
    if capped:
        hits.append(
            f"[stopped at {MAX_MATCHES} matches; "
            "narrow the search to see more]"
        )
    return "\n".join(hits)