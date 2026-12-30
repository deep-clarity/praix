from copy import deepcopy
from email.message import Message
import ipaddress
import json
from types import SimpleNamespace
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import praix.web as web
from praix.agent import Agent
from praix.failure import Retry
from praix.registry import ToolRegistry
from praix.web import (
    CheckedRedirects,
    MAX_BYTES,
    MAX_RESULTS,
    SNIPPET,
    SEARCH_URL,
    SourceLog,
    WebToolError,
    check_url,
    html_to_text,
    http_fetch,
    normalize,
    send,
    split_parts,
    web_search,
)


class FakeResponse:
    """The small part of an urllib response that web.py uses."""

    def __init__(
        self,
        body="",
        url="https://example.com/",
        content_type="text/html; charset=utf-8",
    ):
        self.body = (
            body.encode("utf-8")
            if isinstance(body, str)
            else body
        )
        self.url = url
        self.headers = Message()
        if content_type is not None:
            self.headers["Content-Type"] = content_type

    def read(self, amount=-1):
        return (
            self.body
            if amount < 0
            else self.body[:amount]
        )

    def geturl(self):
        return self.url

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        return False


def http_error(url, code, headers=None):
    """Build the HTTPError shape that urllib would raise."""
    return urllib.error.HTTPError(
        url,
        code,
        "problem",
        headers or Message(),
        None,
    )


class ScriptedClient:
    """A ModelClient stand-in that reads its replies from a list."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, contents, system=None):
        self.calls.append(deepcopy(contents))
        text = (
            self.replies.pop(0)
            if self.replies
            else "I have nothing left."
        )
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": text}]
                    },
                    "finishReason": "STOP",
                }
            ]
        }


class WebTestCase(unittest.TestCase):
    """Every test gets a fresh record, a fake network, and a fake DNS."""

    def setUp(self):
        self.requests = []
        self.answers = []

        for patcher in (
            patch.object(
                web,
                "SOURCES",
                SourceLog(),
            ),
            patch.object(
                web,
                "OPEN",
                self.fake_open,
            ),
            patch.object(
                web,
                "addresses",
                self.fake_addresses,
            ),
            patch.object(
                web,
                "search_key",
                lambda: "tvly-test",
            ),
            patch.object(
                web,
                "RETRY",
                Retry(retries=0),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def fake_addresses(self, host):
        """A literal address resolves to itself; any name is a public one."""
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return ["93.184.215.14"]
        return [host]

    def fake_open(self, request, timeout=None):
        self.requests.append(request)
        answer = self.answers.pop(0)

        if isinstance(answer, BaseException):
            raise answer

        return answer

    def page(
        self,
        body,
        url="https://example.com/a",
        content_type="text/html; charset=utf-8",
    ):
        self.answers.append(
            FakeResponse(
                body,
                url,
                content_type,
            )
        )

    def results(self, *items):
        self.answers.append(
            FakeResponse(
                json.dumps({
                    "results": list(items),
                }),
                SEARCH_URL,
                "application/json; charset=utf-8",
            )
        )


class UrlFenceTest(unittest.TestCase):
    def test_only_web_addresses_are_allowed(self):
        for url in (
            "file:///etc/passwd",
            "ftp://example.com/x",
            "example.com",
        ):
            with self.subTest(url=url), \
                    self.assertRaises(WebToolError):
                check_url(url)

    def test_local_and_private_addresses_are_refused(self):
        for url in (
            "http://127.0.0.1:8000/",
            "http://10.0.0.5/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/",
        ):
            with self.subTest(url=url), \
                    self.assertRaises(WebToolError):
                check_url(url)

    def test_a_public_name_that_resolves_privately_is_refused(self):
        with patch.object(
            web,
            "addresses",
            lambda host: ["192.168.1.20"],
        ):
            with self.assertRaises(WebToolError) as caught:
                check_url(
                    "https://friendly-looking.example/"
                )

        self.assertIn(
            "private or local",
            str(caught.exception),
        )

    def test_a_redirect_to_a_private_address_is_refused(self):
        handler = CheckedRedirects()

        with patch.object(
            web,
            "addresses",
            lambda host: [host],
        ):
            with self.assertRaises(WebToolError):
                handler.redirect_request(
                    None,
                    None,
                    302,
                    "Found",
                    {},
                    "http://127.0.0.1/admin",
                )


class SendTest(WebTestCase):
    def test_it_reads_the_response_and_its_metadata(self):
        self.answers.append(
            FakeResponse(
                "hello",
                "https://example.com/final",
                "text/plain; charset=utf-8",
            )
        )

        reply = send(
            urllib.request.Request(
                "https://example.com/start"
            )
        )

        self.assertEqual(
            reply.url,
            "https://example.com/final",
        )
        self.assertEqual(
            reply.content_type,
            "text/plain",
        )
        self.assertEqual(reply.text, "hello")
        self.assertFalse(reply.cut)

    def test_a_large_response_is_cut_at_the_byte_limit(self):
        self.answers.append(
            FakeResponse(
                b"x" * (MAX_BYTES + 20)
            )
        )

        reply = send(
            urllib.request.Request(
                "https://example.com/a"
            )
        )

        self.assertEqual(
            len(reply.text),
            MAX_BYTES,
        )
        self.assertTrue(reply.cut)

    def test_a_missing_content_type_is_not_assumed_to_be_html(self):
        self.answers.append(
            FakeResponse(
                "hello",
                content_type=None,
            )
        )

        reply = send(
            urllib.request.Request(
                "https://example.com/a"
            )
        )

        self.assertEqual(
            reply.content_type,
            "application/octet-stream",
        )

    def test_an_unknown_charset_falls_back_to_utf8(self):
        self.answers.append(
            FakeResponse(
                "café",
                content_type=(
                    "text/plain; "
                    "charset=made-up-charset"
                ),
            )
        )

        reply = send(
            urllib.request.Request(
                "https://example.com/a"
            )
        )

        self.assertEqual(reply.text, "café")

    def test_a_direct_timeout_becomes_a_message_for_the_model(self):
        self.answers.append(
            TimeoutError("timed out")
        )

        with self.assertRaises(WebToolError) as caught:
            send(
                urllib.request.Request(
                    "https://example.com/a"
                )
            )

        self.assertIn(
            "did not answer",
            str(caught.exception),
        )

    def test_url_errors_distinguish_timeouts_from_other_trouble(self):
        self.answers.extend([
            urllib.error.URLError(
                TimeoutError("timed out")
            ),
            urllib.error.URLError("offline"),
        ])

        with self.assertRaises(WebToolError) as slow:
            send(
                urllib.request.Request(
                    "https://example.com/a"
                )
            )

        with self.assertRaises(WebToolError) as offline:
            send(
                urllib.request.Request(
                    "https://example.com/b"
                )
            )

        self.assertIn(
            "did not answer",
            str(slow.exception),
        )
        self.assertIn(
            "offline",
            str(offline.exception),
        )


class PageTextTest(unittest.TestCase):
    def test_it_keeps_the_title_and_readable_text(self):
        title, text = html_to_text(
            "<html><head><title> Example  Page </title>"
            "<style>hidden style</style></head><body>"
            "<h1>Heading</h1><p>Hello <b>world</b>.</p>"
            "<script>hidden script</script></body></html>"
        )

        self.assertEqual(title, "Example Page")
        self.assertIn("Heading", text)
        self.assertIn("Hello world.", text)
        self.assertNotIn("hidden", text)

    def test_a_body_recovers_from_a_missing_head_end_tag(self):
        title, text = html_to_text(
            "<html><head><title>T</title>"
            "<body><p>Visible words.</p>"
        )

        self.assertEqual(title, "T")
        self.assertEqual(
            text,
            "Visible words.",
        )

    def test_list_items_become_readable_bullets(self):
        _title, text = html_to_text(
            "<body><ul>"
            "<li>One</li>"
            "<li>Two</li>"
            "</ul></body>"
        )

        self.assertEqual(
            text,
            "- One\n- Two",
        )

    def test_whitespace_is_collapsed_and_an_empty_page_stays_empty(
        self,
    ):
        _title, text = html_to_text(
            "<body>"
            "<p>  First   line </p>"
            "<p> Second\nline </p>"
            "</body>"
        )

        self.assertEqual(
            text,
            "First line\n\nSecond line",
        )
        self.assertEqual(
            html_to_text("")[1],
            "",
        )


class SplitPartsTest(unittest.TestCase):
    def test_paragraphs_stay_together_when_they_fit(self):
        parts = split_parts(
            "one\n\ntwo\n\nthree",
            size=10,
        )

        self.assertEqual(
            parts,
            ["one\n\ntwo", "three"],
        )

    def test_one_enormous_paragraph_is_split(self):
        parts = split_parts(
            "x" * 25,
            size=10,
        )

        self.assertEqual(
            "".join(parts),
            "x" * 25,
        )
        self.assertTrue(
            all(
                len(part) <= 10
                for part in parts
            )
        )

    def test_empty_text_still_has_one_part(self):
        self.assertEqual(
            split_parts("", size=10),
            [""],
        )


class FetchTest(WebTestCase):
    def test_a_long_page_says_how_to_read_on_and_is_downloaded_once(
        self,
    ):
        body = "".join(
            f"<p>{'sentence ' * 60}{number}</p>"
            for number in range(40)
        )

        self.page(body)

        first = http_fetch(
            "https://example.com/a"
        )

        self.assertIn(
            "part 1 of",
            first,
        )
        self.assertIn(
            "with this url and part 2",
            first,
        )

        second = http_fetch(
            "https://example.com/a",
            part=2,
        )

        self.assertIn(
            "part 2 of",
            second,
        )
        self.assertEqual(
            len(self.requests),
            1,
        )

    def test_a_missing_page_is_a_message_the_model_can_use(self):
        self.answers.append(
            http_error(
                "https://example.com/a",
                404,
            )
        )

        with self.assertRaises(WebToolError) as caught:
            http_fetch(
                "https://example.com/a"
            )

        self.assertIn(
            "no page",
            str(caught.exception),
        )
        self.assertIn(
            "web_search",
            str(caught.exception),
        )

    def test_a_slow_server_is_a_message_not_a_hang(self):
        self.answers.append(
            urllib.error.URLError(
                TimeoutError("timed out")
            )
        )

        with self.assertRaises(WebToolError) as caught:
            http_fetch(
                "https://example.com/a"
            )

        self.assertIn(
            "did not answer",
            str(caught.exception),
        )

    def test_a_non_text_file_is_refused(self):
        self.page(
            b"%PDF",
            content_type="application/pdf",
        )

        with self.assertRaises(WebToolError) as caught:
            http_fetch(
                "https://example.com/a"
            )

        self.assertIn(
            "not a page of text",
            str(caught.exception),
        )

    def test_a_part_outside_the_page_is_refused(self):
        self.page(
            "<p>Short page.</p>"
        )

        with self.assertRaises(WebToolError) as caught:
            http_fetch(
                "https://example.com/a",
                part=2,
            )

        self.assertIn(
            "there is no part 2",
            str(caught.exception),
        )


class SearchTest(WebTestCase):
    def test_a_missing_key_is_a_message_the_model_can_use(self):
        with patch.object(
            web,
            "search_key",
            lambda: None,
        ):
            with self.assertRaises(WebToolError) as caught:
                web_search("tea history")

        self.assertIn(
            "TAVILY_API_KEY",
            str(caught.exception),
        )
        self.assertEqual(
            self.requests,
            [],
        )

    def test_the_request_carries_the_key_and_the_query(self):
        self.results()

        web_search("tea history")

        request = self.requests[0]

        self.assertEqual(
            request.get_method(),
            "POST",
        )
        self.assertEqual(
            request.get_header(
                "Authorization"
            ),
            "Bearer tvly-test",
        )
        self.assertEqual(
            json.loads(request.data)["query"],
            "tea history",
        )

    def test_normalize_cleans_limits_and_skips_incomplete_results(
        self,
    ):
        data = {
            "results": [
                {
                    "title": "  A   title ",
                    "url": f"https://{number}.example/",
                    "content": "word " * 100,
                }
                for number in range(
                    MAX_RESULTS + 2
                )
            ]
            + [
                {
                    "title": "No address",
                    "content": "skip me",
                }
            ]
        }

        results = normalize(data)

        self.assertEqual(
            len(results),
            MAX_RESULTS,
        )
        self.assertEqual(
            results[0]["title"],
            "A title",
        )
        self.assertLessEqual(
            len(results[0]["snippet"]),
            SNIPPET + 4,
        )
        self.assertTrue(
            results[0]["snippet"].endswith(
                " ..."
            )
        )

    def test_no_results_is_a_useful_answer(self):
        self.results()

        answer = web_search(
            "words nobody indexed"
        )

        self.assertIn(
            "found nothing",
            answer,
        )
        self.assertIn(
            "different words",
            answer,
        )

    def test_fetching_a_result_keeps_its_number(self):
        self.results(
            {
                "title": "Tea",
                "url": "https://a.example/tea",
                "content": "x",
            },
            {
                "title": "Coffee",
                "url": "https://b.example/coffee",
                "content": "y",
            },
        )

        web_search("drinks")

        self.page(
            "<p>All about coffee.</p>",
            url="https://b.example/coffee",
        )

        shown = http_fetch(
            "https://b.example/coffee"
        )

        self.assertTrue(
            shown.startswith("[2] Coffee")
        )

    def test_search_failures_are_explained_without_retrying_blindly(
        self,
    ):
        self.answers.append(
            FakeResponse(
                "not JSON",
                SEARCH_URL,
                "application/json",
            )
        )

        with self.assertRaises(WebToolError) as broken:
            web_search("tea")

        self.assertIn(
            "not JSON",
            str(broken.exception),
        )

        plan = web.search_trouble(
            SimpleNamespace(
                code=432,
                headers=Message(),
            )
        )
        spending = web.search_trouble(
            SimpleNamespace(
                code=433,
                headers=Message(),
            )
        )

        headers = Message()
        headers["Retry-After"] = (
            "Wed, 23 Sep 2026 12:00:00 GMT"
        )

        limited = web.search_trouble(
            SimpleNamespace(
                code=429,
                headers=headers,
            )
        )

        self.assertIn(
            "plan usage limit",
            plan,
        )
        self.assertIn(
            "pay-as-you-go spending limit",
            spending,
        )
        self.assertIn(
            (
                "Retry-After: "
                "Wed, 23 Sep 2026 12:00:00 GMT"
            ),
            limited,
        )


class SourceLogTest(unittest.TestCase):
    def setUp(self):
        self.log = SourceLog()
        self.log.add(
            "https://a.example/",
            "A",
        )

        read = self.log.add(
            "https://b.example/",
            "B",
        )
        read.parts = ["text"]

    def test_the_report_lists_only_what_the_answer_cites(self):
        report = self.log.report(
            "B says so [2]."
        )

        self.assertIn(
            "https://b.example/  (read)",
            report,
        )
        self.assertNotIn(
            "a.example",
            report,
        )

    def test_a_snippet_only_source_is_marked_as_such(self):
        self.assertIn(
            "(search result only)",
            self.log.report(
                "A hints [1]."
            ),
        )

    def test_a_number_nobody_retrieved_is_flagged(self):
        self.assertIn(
            "not a source Praix retrieved",
            self.log.report(
                "See [7]."
            ),
        )

    def test_an_empty_record_reports_nothing(self):
        self.assertEqual(
            SourceLog().report(
                "No sources here."
            ),
            "",
        )


class AgentWebTest(WebTestCase):
    def test_a_refused_address_is_an_observation_and_the_run_goes_on(
        self,
    ):
        tools = ToolRegistry()
        tools.tool(http_fetch)

        self.page(
            (
                "<title>Status</title>"
                "<p>All systems normal.</p>"
            ),
            url="https://status.example/",
        )

        client = ScriptedClient([
            (
                '{"tool": "http_fetch", '
                '"args": {'
                '"url": "http://127.0.0.1:8080/admin"'
                "}}"
            ),
            (
                '{"tool": "http_fetch", '
                '"args": {'
                '"url": "https://status.example/"'
                "}}"
            ),
            "All systems are normal [1].",
        ])

        agent = Agent(
            client,
            tools=tools,
            system="a prompt for testing",
        )

        self.assertEqual(
            agent.run(
                "check the admin page"
            ),
            "All systems are normal [1].",
        )

        refusal = (
            client.calls[1][-1]
            ["parts"][0]["text"]
        )

        self.assertEqual(
            refusal.splitlines()[0],
            "OBSERVATION",
        )
        self.assertIn(
            "private or local",
            refusal,
        )
        self.assertEqual(
            len(self.requests),
            1,
        )
        self.assertIn(
            "(read)",
            web.SOURCES.report(
                "normal [1]"
            ),
        )


if __name__ == "__main__":
    unittest.main()