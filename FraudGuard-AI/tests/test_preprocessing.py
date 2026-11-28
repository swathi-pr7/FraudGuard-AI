import unittest
from core.preprocessing import preprocess_text


class TestPreprocessing(unittest.TestCase):

    def test_lowercase(self):
        self.assertEqual(
            preprocess_text("URGENT MESSAGE"),
            "urgent message"
        )

    def test_whitespace(self):
        self.assertEqual(
            preprocess_text("  Verify   account  "),
            "verify account"
        )

    def test_url_preservation(self):
        self.assertEqual(
            preprocess_text("Visit https://example.com"),
            "visit https://example.com"
        )

    def test_empty_message(self):
        self.assertEqual(preprocess_text(""), "")


if __name__ == "__main__":
    unittest.main()