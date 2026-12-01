"""ko_norm 단위 테스트. 실행: python -m unittest discover -s tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ko_norm import native, normalize, sino  # noqa: E402


class TestNumbers(unittest.TestCase):
    def test_sino(self):
        self.assertEqual(sino(0), "영")
        self.assertEqual(sino(15), "십오")
        self.assertEqual(sino(1250), "천이백오십")
        self.assertEqual(sino(10000), "만")
        self.assertEqual(sino(2026), "이천이십육")
        self.assertEqual(sino(12345678), "천이백삼십사만오천육백칠십팔")

    def test_native(self):
        self.assertEqual(native(3), "세")
        self.assertEqual(native(20), "스무")
        self.assertEqual(native(21), "스물한")
        self.assertEqual(native(99), "아흔아홉")

    def test_counters(self):
        self.assertEqual(normalize("커피 3잔"), "커피 세 잔")
        self.assertEqual(normalize("오후 3시 45분"), "오후 세 시 사십오 분")
        self.assertEqual(normalize("20살 친구 21명"), "스무 살 친구 스물한 명")
        self.assertEqual(normalize("2시간"), "두 시간")
        self.assertEqual(normalize("1번째"), "첫 번째")

    def test_sino_exceptions(self):
        self.assertEqual(normalize("3개월"), "삼 개월")
        self.assertEqual(normalize("6월과 10월"), "유월과 시월")
        self.assertEqual(normalize("100개"), "백 개")

    def test_thousands_separator_and_decimal(self):
        self.assertEqual(normalize("1,250원"), "천이백오십 원")
        self.assertEqual(normalize("3.5%"), "삼 점 오 퍼센트")


class TestEnglish(unittest.TestCase):
    def test_acronyms_and_units(self):
        self.assertEqual(
            normalize("AI 모델을 GPU에서 fine-tuning 하려면 VRAM이 16GB는 필요해요."),
            "에이아이 모델을 지피유에서 파인튜닝 하려면 브이램이 십육 기가바이트는 필요해요.",
        )

    def test_unknown_acronym_is_spelled(self):
        self.assertEqual(normalize("TTS"), "티티에스")


class TestSentences(unittest.TestCase):
    def test_full_sentence(self):
        self.assertEqual(
            normalize("2026년 11월 29일 오후 3시 45분, 1,250원짜리 커피를 3잔 샀다."),
            "이천이십육 년 십일 월 이십구 일 오후 세 시 사십오 분, 천이백오십 원짜리 커피를 세 잔 샀다.",
        )

    def test_plain_korean_unchanged(self):
        s = "간장 공장 공장장은 강 공장장이다."
        self.assertEqual(normalize(s), s)


if __name__ == "__main__":
    unittest.main()
