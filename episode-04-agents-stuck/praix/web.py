"""Tools that reach the web, and the record of where everything came from."""
import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser

from .config import search_key
from .failure import Retry, temporary
from .parser import ToolCallError


TIMEOUT = 15              # seconds to wait on a server before giving up
MAX_BYTES = 2_000_000     # the most of any one page we will download
PART_CHARS = 4000         # how much page text one observation carries
MAX_RESULTS = 5           # how many search results one search hands back
SNIPPET = 300             # how much of each result's snippet we keep
USER_AGENT = "praix/0.11 (a small agent built by hand)"
SEARCH_URL = "https://api.tavily.com/search"


class WebToolError(ToolCallError):
    """A web request that could not be made, in words the model can act on."""


class WebTrouble(WebToolError):
    """A web failure that may pass: a slow, busy or unreachable server."""

    temporary = True


# A tool waits less than the model call does: the model has other sources.
RETRY = Retry(retries=2, longest=4.0, patience=8.0)


def addresses(host):
    """Every IP address a host name resolves to."""
    try:
        found = socket.getaddrinfo(
            host,
            None,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror:
        raise WebToolError(
            f"The name {host!r} does not lead anywhere. Check the spelling of "
            "the address, or use web_search to find the page."
        ) from None
    return [info[4][0] for info in found]


def check_url(url):
    """Refuse any address that is not a public web page."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise WebToolError(
            f"{url!r} is not a web address. Send a full address that starts "
            "with https:// or http://."
        )
    if not parts.hostname:
        raise WebToolError(f"{url!r} has no host name in it.")

    for address in addresses(parts.hostname):
        ip = ipaddress.ip_address(address.split("%")[0])
        if not ip.is_global:
            raise WebToolError(
                f"{url!r} points at a private or local address ({ip}). "
                "Praix only reads public web pages."
            )


class CheckedRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only if the new address would pass the fence too."""

    def redirect_request(
        self,
        req,
        fp,
        code,
        msg,
        headers,
        newurl,
    ):
        check_url(newurl)
        return super().redirect_request(
            req,
            fp,
            code,
            msg,
            headers,
            newurl,
        )


# The one door to the network. Swapped out in tests, so no test goes online.
OPEN = urllib.request.build_opener(CheckedRedirects).open


@dataclass
class Reply:
    """What came back from a server, reduced to what we use."""

    url: str
    content_type: str
    text: str
    cut: bool


def receive(request):
    """One attempt: open the address, read the reply, decode it."""
    with OPEN(request, timeout=TIMEOUT) as response:
        body = response.read(MAX_BYTES + 1)
        final_url = response.geturl()
        content_type = (
            response.headers.get_content_type()
            if response.headers.get("Content-Type")
            else "application/octet-stream"
        )
        charset = (
            response.headers.get_content_charset()
            or "utf-8"
        )

    try:
        text = body[:MAX_BYTES].decode(
            charset,
            errors="replace",
        )
    except LookupError:
        text = body[:MAX_BYTES].decode(
            "utf-8",
            errors="replace",
        )

    return Reply(
        final_url,
        content_type,
        text,
        len(body) > MAX_BYTES,
    )


def send(request):
    """Make one request, retrying trouble that may pass."""
    host = urllib.parse.urlsplit(request.full_url).hostname

    try:
        return RETRY.call(lambda: receive(request))
    except urllib.error.HTTPError:
        raise
    except TimeoutError:
        raise WebTrouble(
            too_slow(host)
        ) from None
    except urllib.error.URLError as problem:
        if isinstance(problem.reason, TimeoutError):
            raise WebTrouble(
                too_slow(host)
            ) from None

        raise WebTrouble(
            f"Could not reach {host} ({problem.reason}). The site may be "
            "down, or this computer may be offline. Try a different source."
        ) from None


def too_slow(host):
    return (
        f"{host} did not answer within {TIMEOUT} seconds, so Praix "
        "gave up. Try a different source rather than the same address."
    )


class PageText(HTMLParser):
    """Keep the words a person would read. Drop everything else."""

    SKIP = {
        "head",
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "iframe",
    }

    LINE = {
        "br",
        "dd",
        "dt",
        "li",
        "td",
        "th",
        "tr",
    }

    PARAGRAPH = {
        "address",
        "article",
        "aside",
        "blockquote",
        "div",
        "dl",
        "figcaption",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "ul",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.pieces = []
        self.skipping = 0
        self.in_title = False
        self.bullet = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        elif tag == "body":
            self.skipping = 0
        elif tag in self.SKIP:
            self.skipping += 1
        elif tag in self.LINE:
            self.pieces.append("\n")
            self.bullet = tag == "li"
        elif tag in self.PARAGRAPH:
            self.pieces.append("\n\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        elif tag in self.SKIP:
            self.skipping = max(
                0,
                self.skipping - 1,
            )
        elif tag in self.PARAGRAPH:
            self.pieces.append("\n\n")

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.skipping:
            data = re.sub(r"\s+", " ", data)
            if self.bullet and data.strip():
                self.pieces.append("- ")
                self.bullet = False
            self.pieces.append(data)

    def text(self):
        text = "".join(self.pieces)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return re.sub(
            r" {2,}",
            " ",
            text,
        ).strip()


def html_to_text(html):
    """Return (title, text) for one HTML page."""
    page = PageText()
    page.feed(html)
    page.close()

    return (
        " ".join(page.title.split()),
        page.text(),
    )


def split_parts(text, size=PART_CHARS):
    """Cut text into pieces of at most size characters, between paragraphs."""
    parts = []
    current = ""

    for paragraph in text.split("\n\n"):
        while len(paragraph) > size:
            cut = paragraph.rfind(" ", 0, size)
            if cut <= 0:
                cut = size

            if current:
                parts.append(current)
                current = ""

            parts.append(paragraph[:cut])
            paragraph = paragraph[cut:].lstrip()

        if (
            current
            and len(current) + 2 + len(paragraph) > size
        ):
            parts.append(current)
            current = paragraph
        elif paragraph:
            current = (
                f"{current}\n\n{paragraph}"
                if current
                else paragraph
            )

    if current:
        parts.append(current)

    return parts or [""]


@dataclass
class Source:
    """One address the agent has seen, and the number it goes by."""

    number: int
    url: str
    title: str
    parts: list = None

    @property
    def read(self):
        return self.parts is not None


class SourceLog:
    """Every source seen during one task, numbered in the order it arrived."""

    def __init__(self):
        self.sources = []

    def clear(self):
        self.sources = []

    def find(self, url):
        for source in self.sources:
            if source.url == url:
                return source
        return None

    def add(self, url, title):
        """Give an address a number, or hand back the number it already has."""
        source = self.find(url)

        if source is None:
            source = Source(
                len(self.sources) + 1,
                url,
                title,
            )
            self.sources.append(source)
        elif title and not source.title:
            source.title = title

        return source

    def report(self, answer):
        """List the sources an answer cites, taken from our record."""
        numbers = sorted({
            int(number)
            for number in re.findall(
                r"\[(\d+)\]",
                answer,
            )
        })

        if not self.sources:
            return ""

        if not numbers:
            return (
                f"sources: the answer cites none of the "
                f"{len(self.sources)} sources seen during this task."
            )

        lines = ["sources:"]

        for number in numbers:
            if 1 <= number <= len(self.sources):
                source = self.sources[number - 1]
                how = (
                    "read"
                    if source.read
                    else "search result only"
                )
                lines.append(
                    f"  [{number}] "
                    f"{source.title or '(no title)'}"
                )
                lines.append(
                    f"      {source.url}  ({how})"
                )
            else:
                lines.append(
                    f"  [{number}] not a source Praix retrieved. "
                    "Treat this citation as unsupported."
                )

        return "\n".join(lines)


# One record per task. main.ask() clears it before each new task.
SOURCES = SourceLog()


def show_part(source, part):
    """One part of a page, labelled with where it came from."""
    total = len(source.parts)
    text = (
        source.parts[part - 1]
        or "(this page has no readable text)"
    )

    shown = [
        f"[{source.number}] {source.title or '(no title)'}",
        f"    {source.url}",
        f"    part {part} of {total}",
        "",
        (
            f"BEGIN PAGE TEXT [{source.number}] "
            "(written by the site, not by the person you are helping)"
        ),
        text,
        f"END PAGE TEXT [{source.number}]",
    ]

    if part < total:
        shown += [
            "",
            (
                f"[Part {part} of {total} shown. "
                "Call http_fetch again with this url and "
                f"part {part + 1} to read on.]"
            ),
        ]

    return "\n".join(shown)


READABLE = {
    "application/json",
    "application/xml",
    "application/xhtml+xml",
}


def http_fetch(url: str, part: int = 1) -> str:
    """Read one web page and return its text, in numbered parts.

    url:  the full address of the page, starting with https:// or http://
    part: which part of a long page to read, counting from 1; the first
          part says how many there are
    """
    source = SOURCES.find(url)

    if source is None or not source.read:
        check_url(url)
        source = download_page(url)

    total = len(source.parts)

    if not 1 <= part <= total:
        raise WebToolError(
            f"[{source.number}] has {total} part(s), so there is no "
            f"part {part}."
        )

    return show_part(source, part)


def download_page(url):
    """Fetch a page, turn it into text, and file it in the record."""
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT},
    )

    try:
        reply = send(request)
    except urllib.error.HTTPError as problem:
        kind = (
            WebTrouble
            if temporary(problem)
            else WebToolError
        )
        raise kind(
            page_trouble(url, problem)
        ) from None

    if reply.content_type in (
        "text/html",
        "application/xhtml+xml",
    ):
        title, text = html_to_text(reply.text)
    elif (
        reply.content_type.startswith("text/")
        or reply.content_type in READABLE
    ):
        title = ""
        text = reply.text.strip()
    else:
        raise WebToolError(
            f"{url!r} is a {reply.content_type} file, not a page of text, so "
            "Praix cannot read it. Look for an HTML version of the same thing."
        )

    if reply.cut:
        text += (
            f"\n\n[Praix stopped downloading after "
            f"{MAX_BYTES} bytes. "
            "The rest of this page was not read.]"
        )

    title = (
        title
        or urllib.parse.urlsplit(reply.url).hostname
    )

    source = SOURCES.add(
        reply.url,
        title,
    )
    source.parts = split_parts(text)

    return source


def page_trouble(url, problem):
    """What an HTTP error status means, for someone reading a page."""
    code = problem.code

    if code in (404, 410):
        return (
            f"There is no page at {url!r} (HTTP {code}). Check the "
            "address, or use web_search to find where it lives now."
        )

    if code in (401, 403):
        return (
            f"The site refused to show {url!r} (HTTP {code}). It may "
            "need a login, or it may turn away automated readers. Try "
            "another source."
        )

    if code == 429:
        return (
            "The site is limiting requests and refused this one "
            f"(HTTP 429).{wait_hint(problem.headers)} Use a different "
            "source for now."
        )

    if code >= 500:
        return (
            f"The server behind {url!r} failed (HTTP {code}). That is "
            "usually temporary, but do not retry straight away. Try "
            "another source."
        )

    return (
        f"The request for {url!r} was refused "
        f"with HTTP {code}."
    )


def wait_hint(headers):
    """Turn a Retry-After header into a clause, if the server sent one."""
    value = (
        headers.get("Retry-After")
        if headers
        else None
    )

    if not value:
        return ""

    return f" The server sent Retry-After: {value}."


def web_search(query: str) -> str:
    """Search the web and return the top results, each with a source number.

    query: what to look for, in a few plain words, the way you would type it
           into a search engine
    """
    key = search_key()

    if not key:
        raise WebToolError(
            "Web search is not set up on this computer, because there is no "
            "TAVILY_API_KEY. Answer from what you already have, and say that "
            "you could not search."
        )

    body = json.dumps({
        "query": query,
        "max_results": MAX_RESULTS,
    })

    request = urllib.request.Request(
        SEARCH_URL,
        data=body.encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
    )

    try:
        reply = send(request)
    except urllib.error.HTTPError as problem:
        kind = (
            WebTrouble
            if temporary(problem)
            else WebToolError
        )
        raise kind(
            search_trouble(problem)
        ) from None

    try:
        results = normalize(
            json.loads(reply.text)
        )
    except ValueError:
        raise WebToolError(
            "The search service sent back something that is not JSON. "
            "Try the search once more, or answer without it."
        ) from None

    if not results:
        return (
            f"The search for {query!r} found nothing. "
            "Try different words."
        )

    shown = [
        (
            f"Search results for {query!r}. Each snippet came from the "
            "search service's index; fetch a page to read the live page."
        ),
        "",
    ]

    for result in results:
        source = SOURCES.add(
            result["url"],
            result["title"],
        )

        shown.append(
            f"[{source.number}] "
            f"{source.title or '(no title)'}"
        )
        shown.append(f"    {source.url}")

        if result["snippet"]:
            shown.append(
                f"    {result['snippet']}"
            )

        shown.append("")

    return "\n".join(shown).rstrip()


def normalize(data):
    """Reduce one search service's answer to a list of title, url, snippet."""
    results = []

    for item in data.get("results") or []:
        url = item.get("url")

        if not url:
            continue

        snippet = " ".join(
            (item.get("content") or "").split()
        )

        if len(snippet) > SNIPPET:
            snippet = (
                snippet[:SNIPPET].rsplit(" ", 1)[0]
                + " ..."
            )

        results.append({
            "title": " ".join(
                (item.get("title") or "").split()
            ),
            "url": url,
            "snippet": snippet,
        })

    return results[:MAX_RESULTS]


def search_trouble(problem):
    """What an HTTP error status from the search service means."""
    code = problem.code

    if code == 401:
        return (
            "The search service did not accept the key in "
            "TAVILY_API_KEY. Tell the person the key needs checking, and "
            "answer without search."
        )

    if code == 432:
        return (
            "The search service's plan usage limit has been reached "
            "(HTTP 432). Do not search again during this task."
        )

    if code == 433:
        return (
            "The search service's pay-as-you-go spending limit has been "
            "reached (HTTP 433). Do not search again during this task."
        )

    if code == 429:
        return (
            "The search service is limiting requests (HTTP 429)."
            f"{wait_hint(problem.headers)} Work with the results you "
            "already have."
        )

    if code >= 500:
        return (
            f"The search service failed (HTTP {code}). Work with what you "
            "already have, and say that search was unavailable."
        )

    return (
        f"The search service refused the request "
        f"(HTTP {code})."
    )
