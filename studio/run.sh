#!/usr/bin/env bash
# Koon Studio 실행: 가상환경 준비 → 캐릭터 등록(처음 한 번) → 서버 실행 → 브라우저 열기
set -euo pipefail
cd "$(dirname "$0")/.."
export COQUI_TOS_AGREED=1
PORT="${PORT:-7860}"

if [ ! -x .venv/bin/python ]; then
  echo "가상환경을 만드는 중… (처음 한 번, 몇 분 걸려요)"
  uv venv -q .venv --python 3.11
  uv pip install -q --python .venv/bin/python -r studio/requirements.txt
fi

if [ ! -f voices/voices.json ]; then
  echo "캐릭터를 등록하는 중… (처음 한 번, 데이터셋 약 600MB와 모델 약 1.8GB를 받아요)"
  .venv/bin/python -m studio.build_voices
fi

( for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${PORT}/api/voices" >/dev/null; then open "http://127.0.0.1:${PORT}"; break; fi
    sleep 1
  done ) &

echo "서버를 켜는 중… 모델을 불러오면 브라우저가 열려요 (http://127.0.0.1:${PORT})"
exec .venv/bin/python -m studio.server
