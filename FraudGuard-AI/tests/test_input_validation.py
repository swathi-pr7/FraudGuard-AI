import unittest
from core.preprocessing import validate_input


class TestInputValidation(unittest.TestCase):

    def test_empty_input(self):
        self.assertFalse(validate_input("")[0])

    def test_invalid_input(self):
        self.assertFalse(validate_input(None)[0])

    def test_short_input(self):
        self.assertFalse(validate_input("Hi")[0])

    def test_valid_input(self):
        self.assertTrue(
            validate_input("Verify your account")[0]
        )


if __name__ == "__main__":
    unittest.main()