"""studio.textsplit 단위 테스트."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from studio.textsplit import split_text  # noqa: E402


class TestSplitText(unittest.TestCase):
    def test_sentence_punctuation(self):
        self.assertEqual(split_text("안녕. 반가워요? 네!"), ["안녕.", "반가워요?", "네!"])

    def test_newline_is_boundary(self):
        self.assertEqual(split_text("가\n나"), ["가", "나"])

    def test_long_run_without_spaces_is_hard_cut(self):
        text = "가" * 200
        parts = split_text(text)
        self.assertTrue(all(len(p) <= 90 for p in parts))
        self.assertEqual("".join(parts), text)

    def test_long_sentence_splits_after_comma(self):
        text = "가" * 60 + ", " + "나" * 58
        self.assertEqual(split_text(text), ["가" * 60 + ",", "나" * 58])

    def test_long_sentence_splits_on_spaces(self):
        text = " ".join(["단어"] * 50)  # 149자
        parts = split_text(text)
        self.assertTrue(all(len(p) <= 90 for p in parts))
        self.assertEqual(" ".join(parts), text)

    def test_only_symbols_gives_empty(self):
        self.assertEqual(split_text("... !!!   "), [])


if __name__ == "__main__":
    unittest.main()
