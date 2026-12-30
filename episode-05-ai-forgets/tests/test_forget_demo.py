"""Exercise the commands viewers run from the downloaded episode folder."""
import re
import subprocess
import sys
import unittest
from pathlib import Path


def run_demo(*args):
    return subprocess.check_output(
        [sys.executable, "forget_demo.py", *args],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
    )


def rules(output):
    return re.findall(r"rule in request: (yes|NO)", output)


class InboxDemoTests(unittest.TestCase):
    def test_window_loses_the_task(self):
        self.assertEqual(rules(run_demo("window")), ["yes"] * 4 + ["NO"] * 9)

    def test_student_and_reference_keep_the_task(self):
        for mode in ("mine", "praix"):
            with self.subTest(mode=mode):
                self.assertEqual(rules(run_demo(mode)), ["yes"] * 13)

    def test_rule_in_first_page(self):
        self.assertEqual(rules(run_demo("hidden")), ["NO"] + ["yes"] * 6 + ["NO"] * 6)

    def test_room_for_all_pages(self):
        self.assertIn("ended  > gave up", run_demo("all"))
        self.assertEqual(rules(run_demo("all", "12", "200000")), ["yes"] * 13)

    def test_summary_preserves_task(self):
        output = run_demo("praix", "24", "5000")
        self.assertIn("extra request to write notes", output)
        self.assertEqual(rules(output), ["yes"] * 25)
