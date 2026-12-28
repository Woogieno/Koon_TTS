"""XTTS 한국어 글자 수 제한(약 95자)에 맞게 대사를 조각으로 나눈다."""
import re

_SENTENCE = re.compile(r"(?<=[.?!])\s+|\n")
_READABLE = re.compile(r"[0-9A-Za-z가-힣ㄱ-ㅎㅏ-ㅣ]")


def _pack(words, sep, limit):
    """단어들을 sep으로 이어 붙이되 limit을 넘지 않게 묶는다."""
    parts, cur = [], ""
    for word in words:
        cand = word if not cur else cur + sep + word
        if len(cand) <= limit:
            cur = cand
            continue
        if cur:
            parts.append(cur)
        cur = word
    if cur:
        parts.append(cur)
    return parts


def _split_long(sentence, limit):
    if len(sentence) <= limit:
        return [sentence]
    # 1) 쉼표 뒤에서 나누기
    clauses = [c.strip() for c in re.split(r"(?<=,)\s*", sentence) if c.strip()]
    if len(clauses) > 1:
        return [p for c in _pack(clauses, " ", limit) for p in _split_long(c, limit)]
    # 2) 공백에서 나누기
    words = sentence.split()
    if len(words) > 1:
        return [p for w in _pack(words, " ", limit) for p in _split_long(w, limit)]
    # 3) 강제로 자르기
    return [sentence[i:i + limit] for i in range(0, len(sentence), limit)]


def split_text(text: str, limit: int = 90) -> list[str]:
    parts = []
    for sentence in _SENTENCE.split(text):
        sentence = sentence.strip()
        if sentence:
            parts.extend(_split_long(sentence, limit))
    return [p for p in parts if _READABLE.search(p)]
