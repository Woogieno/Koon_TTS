"""Korean TTS text normalizer: numbers -> Hangul readings, English acronyms -> Hangul."""
import re

# ---------- numbers ----------
_DIGITS = "영일이삼사오육칠팔구"
_SMALL_UNITS = ["", "십", "백", "천"]
_BIG_UNITS = ["", "만", "억", "조", "경"]


def _sino_under_10000(n: int) -> str:
    out = ""
    for pos in range(3, -1, -1):
        d = (n // 10 ** pos) % 10
        if d == 0:
            continue
        # 십/백/천 앞의 '일'은 생략 (천이백, 십오)
        out += ("" if (d == 1 and pos > 0) else _DIGITS[d]) + _SMALL_UNITS[pos]
    return out


def sino(n: int) -> str:
    """한자어 수사: 1250 -> 천이백오십, 10000 -> 만"""
    if n == 0:
        return "영"
    parts = []
    group = 0
    while n > 0:
        chunk = n % 10000
        if chunk:
            word = _sino_under_10000(chunk)
            if group == 1 and chunk == 1:
                word = ""  # 일만 -> 만
            parts.append(word + _BIG_UNITS[group])
        n //= 10000
        group += 1
    return "".join(reversed(parts))


_NATIVE_ONES = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
_NATIVE_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]


def native(n: int) -> str:
    """고유어 관형 수사 (1~99): 3 -> 세, 20 -> 스무, 21 -> 스물한"""
    if n == 20:
        return "스무"
    return _NATIVE_TENS[n // 10] + _NATIVE_ONES[n % 10]


# 고유어로 읽는 단위 (긴 것부터 검사). '개월', '번지'처럼 한자어로 읽는 것은 먼저 걸러냄.
_SINO_EXCEPTIONS = ["개월", "번지", "번길", "대1", "시즌"]
_NATIVE_COUNTERS = ["시간", "번째", "그릇", "켤레", "가지", "마리", "시", "잔", "개", "명",
                    "살", "번", "권", "병", "장", "달", "곳", "벌", "통", "채", "척", "줄"]

_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)(\s*)")


def _read_number(match: re.Match) -> str:
    num_str, space = match.group(1), match.group(2)
    rest = match.string[match.end():]

    if "." in num_str:  # 소수: 3.5 -> 삼 점 오
        int_part, frac = num_str.split(".")
        return sino(int(int_part)) + " 점 " + "".join(_DIGITS[int(c)] for c in frac) + space

    n = int(num_str)
    is_exception = any(rest.startswith(e) for e in _SINO_EXCEPTIONS)
    counter = next((c for c in _NATIVE_COUNTERS if rest.startswith(c)), None)

    if counter and not is_exception and 1 <= n <= 99:
        if n == 1 and counter == "번째":
            return "첫 "
        return native(n) + " "
    if rest.startswith("월") and n in (6, 10):  # 유월, 시월
        return "유" if n == 6 else "시"
    word = sino(n)
    # 단위가 바로 붙어 있으면 한 칸 띄움 (천이백오십 원)
    return word + (space if space else (" " if rest[:1] and not rest[:1].isspace() else ""))


# ---------- English ----------
_UNIT_AFTER_NUMBER = {
    "TB": "테라바이트", "GB": "기가바이트", "MB": "메가바이트", "KB": "킬로바이트",
    "GHz": "기가헤르츠", "MHz": "메가헤르츠", "kg": "킬로그램", "km": "킬로미터",
    "cm": "센티미터", "mm": "밀리미터", "ms": "밀리초", "%": "퍼센트",
}

WORDS = {
    "fine-tuning": "파인튜닝", "fine tuning": "파인튜닝", "finetuning": "파인튜닝",
    "VRAM": "브이램", "RAM": "램", "OK": "오케이", "Wi-Fi": "와이파이", "WiFi": "와이파이",
    "Python": "파이썬", "Kaggle": "캐글", "Colab": "코랩", "GitHub": "깃허브",
    "email": "이메일", "e-mail": "이메일",
}

_LETTERS = {
    "A": "에이", "B": "비", "C": "씨", "D": "디", "E": "이", "F": "에프", "G": "지",
    "H": "에이치", "I": "아이", "J": "제이", "K": "케이", "L": "엘", "M": "엠", "N": "엔",
    "O": "오", "P": "피", "Q": "큐", "R": "알", "S": "에스", "T": "티", "U": "유",
    "V": "브이", "W": "더블유", "X": "엑스", "Y": "와이", "Z": "제트",
}


def _spell_acronym(m: re.Match) -> str:
    return "".join(_LETTERS[c] for c in m.group(0))


def normalize(text: str) -> str:
    # 1) 숫자 속 천 단위 쉼표 제거: 1,250 -> 1250
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)

    # 2) 숫자 뒤 단위: 16GB -> 16 기가바이트
    for unit, reading in sorted(_UNIT_AFTER_NUMBER.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"(\d)\s*{re.escape(unit)}(?![A-Za-z])", rf"\1 {reading}", text)

    # 3) 사전에 있는 영어 단어
    for word, reading in sorted(WORDS.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", reading, text)

    # 4) 남은 대문자 약어는 한 글자씩: GPU -> 지피유, AI -> 에이아이
    text = re.sub(r"(?<![A-Za-z])[A-Z]{2,}(?![A-Za-z])", _spell_acronym, text)

    # 5) 숫자 읽기
    text = _NUM_RE.sub(_read_number, text)

    return re.sub(r"[ \t]{2,}", " ", text).strip()


if __name__ == "__main__":
    tests = [
        "2026년 11월 29일 오후 3시 45분, 1,250원짜리 커피를 3잔 샀다.",
        "AI 모델을 GPU에서 fine-tuning 하려면 VRAM이 16GB는 필요해요.",
        "6월과 10월에 3개월씩, 20살 친구 21명이 1번째로 왔다. 확률은 3.5%",
        "10000원, 12345678원, 100개, 2시간 30분",
    ]
    for t in tests:
        print(t)
        print("  ->", normalize(t))
