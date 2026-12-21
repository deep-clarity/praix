from copy import deepcopy
from datetime import datetime, timezone
from email.message import Message
import io
import json
import unittest
import urllib.error
from unittest import mock

import praix.web as web
from praix.agent import (
    FAILURE_LIMIT,
    LAST_STEP,
    Agent,
)
from praix.conversation import Conversation
from praix.failure import (
    BREAK_AFTER,
    Breaker,
    Retry,
    retry_after,
    temporary,
)
from praix.model import (
    ModelClient,
    ModelError,
    model_error,
)
from praix.registry import ToolRegistry
from praix.web import (
    SourceLog,
    WebTrouble,
    http_fetch,
)


def http_error(
    code,
    body=None,
    wait=None,
):
    """The HTTPError urllib would raise, with a JSON body if supplied."""
    headers = Message()

    if wait is not None:
        headers["Retry-After"] = str(wait)

    fp = (
        io.BytesIO(
            json.dumps(body).encode()
        )
        if body
        else None
    )

    return urllib.error.HTTPError(
        "https://x.test/",
        code,
        "problem",
        headers,
        fp,
    )


def flaky(*outcomes):
    """An action that raises or returns each outcome in turn."""
    script = list(outcomes)
    calls = []

    def action():
        calls.append(1)
        outcome = script.pop(0)

        if isinstance(
            outcome,
            BaseException,
        ):
            raise outcome

        return outcome

    return action, calls


class FakeResponse(io.BytesIO):
    """Enough of an HTTP response for json.load and a with block."""

    def __enter__(self):
        return self

    def __exit__(self, *details):
        self.close()


def gemini(text):
    return {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": text}
                    ]
                },
                "finishReason": "STOP",
            }
        ]
    }


class RetryTest(unittest.TestCase):
    def policy(
        self,
        chance=1.0,
        **options,
    ):
        self.sleeps = []

        return Retry(
            sleep=self.sleeps.append,
            chance=lambda: chance,
            **options,
        )

    def test_a_temporary_failure_is_retried_until_it_passes(
        self,
    ):
        action, calls = flaky(
            http_error(503),
            ConnectionResetError(),
            "ok",
        )

        self.assertEqual(
            self.policy().call(action),
            "ok",
        )
        self.assertEqual(
            len(calls),
            3,
        )
        self.assertEqual(
            self.sleeps,
            [1.0, 2.0],
        )

    def test_the_waits_double_up_to_a_ceiling(self):
        action, _ = flaky(
            *[TimeoutError()] * 7
        )

        retry = self.policy(
            retries=6,
            longest=5.0,
            patience=100.0,
        )

        with self.assertRaises(
            TimeoutError
        ):
            retry.call(action)

        self.assertEqual(
            self.sleeps,
            [
                1.0,
                2.0,
                4.0,
                5.0,
                5.0,
                5.0,
            ],
        )

    def test_jitter_picks_a_wait_below_the_ceiling(
        self,
    ):
        action, _ = flaky(
            TimeoutError(),
            TimeoutError(),
            "ok",
        )

        self.policy(
            chance=0.25
        ).call(action)

        self.assertEqual(
            self.sleeps,
            [0.25, 0.5],
        )

    def test_a_permanent_failure_is_raised_at_once(
        self,
    ):
        action, calls = flaky(
            http_error(400),
            "never reached",
        )

        with self.assertRaises(
            urllib.error.HTTPError
        ):
            self.policy().call(action)

        self.assertEqual(
            (
                len(calls),
                self.sleeps,
            ),
            (1, []),
        )

    def test_the_retry_ceiling_is_honoured(self):
        problem = http_error(503)

        action, calls = flaky(
            *[problem] * 10
        )

        with self.assertRaises(
            urllib.error.HTTPError
        ) as caught:
            self.policy(
                retries=3
            ).call(action)

        self.assertIs(
            caught.exception,
            problem,
        )
        self.assertEqual(
            len(calls),
            4,
        )
        self.assertEqual(
            len(self.sleeps),
            3,
        )

    def test_the_server_says_how_long_to_wait(
        self,
    ):
        action, _ = flaky(
            http_error(
                429,
                wait=7,
            ),
            "ok",
        )

        self.policy().call(action)

        self.assertEqual(
            self.sleeps,
            [7.0],
        )

    def test_a_wait_longer_than_our_patience_is_not_started(
        self,
    ):
        action, calls = flaky(
            http_error(
                429,
                wait=120,
            ),
            "ok",
        )

        with self.assertRaises(
            urllib.error.HTTPError
        ):
            self.policy(
                patience=60.0
            ).call(action)

        self.assertEqual(
            (
                len(calls),
                self.sleeps,
            ),
            (1, []),
        )

    def test_each_retry_is_reported_before_its_wait(
        self,
    ):
        heard = []
        retry = self.policy()

        retry.report = (
            lambda problem, number, pause:
            heard.append(
                (
                    type(problem).__name__,
                    number,
                    pause,
                    len(self.sleeps),
                )
            )
        )

        action, _ = flaky(
            TimeoutError(),
            "ok",
        )

        retry.call(action)

        self.assertEqual(
            heard,
            [
                (
                    "TimeoutError",
                    1,
                    1.0,
                    0,
                )
            ],
        )


class ClassifyTest(unittest.TestCase):
    def test_what_may_pass_and_what_will_not(
        self,
    ):
        temporary_problems = (
            http_error(429),
            http_error(503),
            TimeoutError(),
            ConnectionResetError(),
            urllib.error.URLError("x"),
            WebTrouble("slow"),
        )

        for problem in temporary_problems:
            self.assertTrue(
                temporary(problem),
                problem,
            )

        permanent_problems = (
            http_error(400),
            http_error(403),
            http_error(404),
            ValueError(),
            PermissionError(),
            KeyError("x"),
        )

        for problem in permanent_problems:
            self.assertFalse(
                temporary(problem),
                problem,
            )

    def test_retry_after_reads_seconds_and_dates(
        self,
    ):
        now = datetime(
            2026,
            10,
            21,
            7,
            27,
            30,
            tzinfo=timezone.utc,
        )

        self.assertEqual(
            retry_after("12"),
            12.0,
        )
        self.assertEqual(
            retry_after(
                "Wed, 21 Oct 2026 07:28:00 GMT",
                now,
            ),
            30.0,
        )
        self.assertIsNone(
            retry_after("soon")
        )
        self.assertIsNone(
            retry_after(None)
        )

    def test_a_tool_is_switched_off_after_failing_in_a_row(
        self,
    ):
        breaker = Breaker()

        for _ in range(
            BREAK_AFTER - 1
        ):
            breaker.failed(
                "http_fetch"
            )

        self.assertFalse(
            breaker.tripped(
                "http_fetch"
            )
        )

        breaker.worked(
            "http_fetch"
        )

        for _ in range(
            BREAK_AFTER
        ):
            breaker.failed(
                "http_fetch"
            )

        self.assertTrue(
            breaker.tripped(
                "http_fetch"
            )
        )
        self.assertFalse(
            breaker.tripped(
                "read_file"
            )
        )


class ModelFailureTest(unittest.TestCase):
    def client(self, *answers):
        self.sleeps = []
        self.urls = []
        script = list(answers)

        def fake_urlopen(
            request,
            timeout=None,
        ):
            self.urls.append(
                request.full_url
            )

            answer = script.pop(0)

            if isinstance(
                answer,
                BaseException,
            ):
                raise answer

            return FakeResponse(
                json.dumps(answer).encode()
            )

        patchers = (
            mock.patch(
                "praix.model.require_key",
                return_value="TEST-KEY",
            ),
            mock.patch(
                "urllib.request.urlopen",
                fake_urlopen,
            ),
        )

        for patcher in patchers:
            patcher.start()
            self.addCleanup(
                patcher.stop
            )

        return ModelClient(
            retry=Retry(
                sleep=self.sleeps.append,
                chance=lambda: 0.5,
            )
        )

    def test_gemini_is_retried_through_a_busy_moment(
        self,
    ):
        busy = {
            "error": {
                "code": 503,
                "status": "UNAVAILABLE",
                "message": (
                    "The model is overloaded."
                ),
            }
        }

        client = self.client(
            http_error(
                503,
                busy,
            ),
            gemini("Tokyo."),
        )

        self.assertEqual(
            client.reply_text(
                "capital of Japan?"
            ),
            "Tokyo.",
        )
        self.assertEqual(
            len(self.urls),
            2,
        )
        self.assertEqual(
            self.sleeps,
            [0.5],
        )

    def test_a_bad_key_is_not_retried_and_says_why(
        self,
    ):
        bad = {
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "message": (
                    "API key not valid."
                ),
            }
        }

        client = self.client(
            http_error(
                400,
                bad,
            )
        )

        with self.assertRaises(
            ModelError
        ) as caught:
            client.generate([
                {
                    "role": "user",
                    "parts": [
                        {"text": "hi"}
                    ],
                }
            ])

        self.assertEqual(
            str(caught.exception),
            "HTTP 400: API key not valid.",
        )
        self.assertEqual(
            self.sleeps,
            [],
        )

    def test_gemini_says_how_long_to_wait(
        self,
    ):
        body = {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded."
                ),
                "details": [
                    {
                        "@type": (
                            "type.googleapis.com/"
                            "google.rpc.RetryInfo"
                        ),
                        "retryDelay": "17s",
                    }
                ],
            }
        }

        problem = model_error(
            http_error(
                429,
                body,
            )
        )

        self.assertEqual(
            (
                problem.wait,
                problem.temporary,
            ),
            (17.0, True),
        )

    def test_a_daily_quota_will_not_pass_today(
        self,
    ):
        body = {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded."
                ),
                "details": [
                    {
                        "violations": [
                            {
                                "quotaId": (
                                    "GenerateRequestsPer"
                                    "DayPerProjectPerModel"
                                )
                            }
                        ]
                    },
                    {
                        "retryDelay": "1s"
                    },
                ],
            }
        }

        self.assertFalse(
            model_error(
                http_error(
                    429,
                    body,
                )
            ).temporary
        )

    def test_only_opening_a_stream_is_retried(
        self,
    ):
        client = self.client()

        client._open = mock.Mock(
            side_effect=[
                TimeoutError(),
                BrokenStream(),
            ]
        )

        events = []

        with self.assertRaises(
            ConnectionResetError
        ):
            for event in client.stream([]):
                events.append(event)

        self.assertEqual(
            events,
            [{"n": 1}],
        )
        self.assertEqual(
            client._open.call_count,
            2,
        )
        self.assertEqual(
            self.sleeps,
            [0.5],
        )


class BrokenStream(FakeResponse):
    """A stream that sends one event and then breaks."""

    def __iter__(self):
        yield b'data: {"n": 1}\n'
        raise ConnectionResetError(
            "the stream broke"
        )


class ConversationFailureTest(
    unittest.TestCase
):
    def test_a_failed_request_takes_its_question_back(
        self,
    ):
        client = mock.Mock()

        client.generate.side_effect = (
            TimeoutError("timed out")
        )

        chat = Conversation(client)

        with self.assertRaises(
            TimeoutError
        ):
            chat.send("hello")

        self.assertEqual(
            chat.turns,
            [],
        )

    def test_a_reply_without_text_is_a_failure_not_an_answer(
        self,
    ):
        client = mock.Mock()

        client.generate.return_value = {
            "candidates": [
                {
                    "content": {},
                    "finishReason": (
                        "SAFETY"
                    ),
                }
            ]
        }

        chat = Conversation(client)

        with self.assertRaises(
            ModelError
        ) as caught:
            chat.send("hello")

        self.assertIn(
            "SAFETY",
            str(caught.exception),
        )
        self.assertEqual(
            chat.turns,
            [],
        )

    def test_a_stream_that_never_started_takes_its_question_back(
        self,
    ):
        client = mock.Mock()

        client.stream.side_effect = (
            ConnectionResetError()
        )

        chat = Conversation(client)

        with self.assertRaises(
            ConnectionResetError
        ):
            chat.send_stream("hello")

        self.assertEqual(
            chat.turns,
            [],
        )


FETCHED = []


def fetch(url: str) -> str:
    """Fetch a page from a site that never answers."""
    FETCHED.append(url)
    raise WebTrouble(
        f"{url} did not answer."
    )


def lookup(key: str) -> str:
    """Look up a key that does not exist."""
    raise KeyError(key)


class ScriptedClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(
        self,
        contents,
        system=None,
    ):
        self.calls.append(
            deepcopy(contents)
        )

        reply = (
            self.replies.pop(0)
            if self.replies
            else "Nothing left."
        )

        if isinstance(
            reply,
            BaseException,
        ):
            raise reply

        return gemini(reply)


def request(name, **args):
    return json.dumps({
        "tool": name,
        "args": args,
    })


class AgentFailureTest(unittest.TestCase):
    def setUp(self):
        FETCHED.clear()

        self.tools = ToolRegistry()
        self.tools.tool(fetch)
        self.tools.tool(lookup)

    def agent(
        self,
        replies,
        **options,
    ):
        self.client = ScriptedClient(
            replies
        )

        return Agent(
            self.client,
            tools=self.tools,
            system="a prompt for testing",
            **options,
        )

    def test_a_model_that_cannot_be_reached_ends_the_run_honestly(
        self,
    ):
        agent = self.agent([
            request(
                "lookup",
                key="x",
            ),
            ModelError(
                "The model is overloaded.",
                status=503,
                temporary=True,
            ),
        ])

        answer = agent.run(
            "look it up"
        )

        self.assertEqual(
            answer,
            (
                "I stopped at step 2 because the model "
                "could not be reached (ModelError: "
                "HTTP 503: The model is overloaded.). "
                "I did not reach an answer."
            ),
        )
        self.assertEqual(
            [
                step.kind
                for step in agent.steps
            ],
            [
                "tool",
                "no reply",
            ],
        )

        roles = [
            turn["role"]
            for turn in agent.chat.turns
        ]

        self.assertEqual(
            roles,
            ["user", "model"],
        )

    def test_a_failure_tells_the_model_whether_to_try_again(
        self,
    ):
        agent = self.agent([
            request(
                "lookup",
                key="x",
            ),
            "Done.",
        ])

        agent.run(
            "look it up"
        )

        sent = (
            agent.chat.turns[2]
            ["parts"][0]["text"]
        )

        self.assertIn(
            "lookup failed with KeyError: 'x'",
            sent,
        )
        self.assertIn(
            "will fail the same way",
            sent,
        )

    def test_a_tool_that_keeps_failing_is_switched_off(
        self,
    ):
        replies = [
            request(
                "fetch",
                url=f"https://{number}.test/",
            )
            for number in range(
                BREAK_AFTER + 1
            )
        ]

        agent = self.agent(
            replies + ["Done."]
        )

        agent.run(
            "fetch pages"
        )

        self.assertEqual(
            len(FETCHED),
            BREAK_AFTER,
        )

        last = (
            agent.steps[BREAK_AFTER]
            .outcome
        )

        self.assertTrue(
            last.startswith(
                "Praix did not run fetch."
            )
        )

    def test_a_run_of_failures_gets_one_last_step(
        self,
    ):
        replies = [
            request(
                "lookup",
                key=str(number),
            )
            for number in range(
                FAILURE_LIMIT
            )
        ]

        replies.append(
            "Nothing found."
        )

        agent = self.agent(replies)

        self.assertEqual(
            agent.run(
                "look them up"
            ),
            "Nothing found.",
        )
        self.assertEqual(
            len(agent.steps),
            FAILURE_LIMIT + 1,
        )

        last_message = (
            self.client.calls[-1][-1]
            ["parts"][0]["text"]
        )

        self.assertTrue(
            last_message.endswith(
                LAST_STEP
            )
        )


class WebRetryTest(unittest.TestCase):
    def test_a_busy_site_is_tried_again_before_the_model_hears(
        self,
    ):
        answers = [
            http_error(503),
            FakePage(),
        ]
        sleeps = []

        def fake_open(
            request,
            timeout=None,
        ):
            answer = answers.pop(0)

            if isinstance(
                answer,
                BaseException,
            ):
                raise answer

            return answer

        public = lambda host: [
            "93.184.215.14"
        ]

        policy = Retry(
            sleep=sleeps.append,
            chance=lambda: 1.0,
        )

        with mock.patch.object(
            web,
            "OPEN",
            fake_open,
        ), mock.patch.object(
            web,
            "addresses",
            public,
        ), mock.patch.object(
            web,
            "SOURCES",
            SourceLog(),
        ), mock.patch.object(
            web,
            "RETRY",
            policy,
        ):
            shown = http_fetch(
                "https://example.com/a"
            )

        self.assertIn(
            "Hello",
            shown,
        )
        self.assertEqual(
            sleeps,
            [1.0],
        )


class FakePage(FakeResponse):
    """A small HTML page, as urllib would hand it over."""

    def __init__(self):
        super().__init__(
            b"<title>A</title><p>Hello</p>"
        )

        self.headers = Message()
        self.headers[
            "Content-Type"
        ] = (
            "text/html; charset=utf-8"
        )

    def geturl(self):
        return "https://example.com/a"


if __name__ == "__main__":
    unittest.main()
