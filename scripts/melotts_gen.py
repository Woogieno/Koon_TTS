"""MeloTTS 한국어 일괄 생성 스크립트.

사용법:
    python melotts_gen.py [sentences.txt] [out_dir]

- 문장 파일은 한 줄에 한 문장.
- 각 문장은 ko_norm.normalize()로 숫자/영어를 한글 발음으로 바꾼 뒤 합성한다.
- 결과는 out_dir/01.wav, 02.wav ... 로 저장된다.

MeloTTS는 Python 3.10 환경이 필요하다 (notebooks/korean-tts-melotts.ipynb 참고).
"""
import os
import sys

os.environ.setdefault("HF_HOME", "/tmp/hf")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), "/kaggle/working"]

from ko_norm import normalize  # noqa: E402
from melo.api import TTS  # noqa: E402

src = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/sentences.txt"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working/out"
os.makedirs(out_dir, exist_ok=True)

with open(src, encoding="utf-8") as f:
    texts = [line.strip() for line in f if line.strip()]

model = TTS(language="KR", device="cpu")
spk = model.hps.data.spk2id["KR"]

for i, text in enumerate(texts, 1):
    norm = normalize(text)
    model.tts_to_file(norm, spk, f"{out_dir}/{i:02d}.wav", speed=1.0)
    print("saved", i, norm)
