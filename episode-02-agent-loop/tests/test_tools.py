import unittest

from praix.tools import calculator


class CalculatorTest(unittest.TestCase):
    def test_it_multiplies_correctly(self):
        self.assertEqual(calculator("48627 * 91384"), "4443729768")

    def test_it_respects_parentheses_and_precedence(self):
        self.assertEqual(calculator("2 + 3 * 4"), "14")
        self.assertEqual(calculator("(2 + 3) * 4"), "20")

    def test_it_handles_negative_numbers(self):
        self.assertEqual(calculator("-7 + 2"), "-5")

    def test_it_refuses_a_function_call(self):
        with self.assertRaises(ValueError):
            calculator("__import__('os').system('echo oops')")

    def test_it_refuses_a_bare_name(self):
        with self.assertRaises(ValueError):
            calculator("price * 2")

    def test_it_refuses_boolean_constants(self):
        with self.assertRaises(ValueError):
            calculator("True + 1")


if __name__ == "__main__":
    unittest.main()
