"""XTTS-v2 한국어 생성 스크립트 (목소리 복제 지원).

사용법:
    python xtts_gen.py "문장" out.wav [speaker.wav]

- speaker.wav(6~10초 참조 음성)를 주면 그 목소리로, 없으면 내장 화자(Ana Florence)로 합성한다.
- 문장은 ko_norm.normalize()로 숫자/영어를 한글 발음으로 바꾼 뒤 합성한다.
- GPU(CUDA)가 필요하다 (notebooks/korean-tts-xtts.ipynb 참고).

XTTS-v2 모델은 Coqui Public Model License(비상업용)를 따른다.
"""
import os
import sys

os.environ["COQUI_TOS_AGREED"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), "/kaggle/working"]

from ko_norm import normalize  # noqa: E402
from TTS.api import TTS  # noqa: E402

text, out = sys.argv[1], sys.argv[2]
ref = sys.argv[3] if len(sys.argv) > 3 else None

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
kw = {"speaker_wav": ref} if ref else {"speaker": "Ana Florence"}
tts.tts_to_file(text=normalize(text), language="ko", file_path=out, **kw)
print("saved", out, normalize(text))
