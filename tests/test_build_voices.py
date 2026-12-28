"""studio.build_voices 보조 함수 테스트."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from studio.build_voices import josa  # noqa: E402


class TestJosa(unittest.TestCase):
    def test_batchim(self):
        self.assertEqual(josa("민준"), "이에요")

    def test_no_batchim(self):
        self.assertEqual(josa("시우"), "예요")
        self.assertEqual(josa("KSS 성우"), "예요")


if __name__ == "__main__":
    unittest.main()
