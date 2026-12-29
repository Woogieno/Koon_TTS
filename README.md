# Koon_TTS

Kaggle 무료 GPU로 진행한 **한국어 TTS(음성 합성) 사이드 프로젝트**입니다.
사전학습 모델(MeloTTS, XTTS-v2)로 한국어 음성을 만들고, 모델이 자주 틀리는 **숫자·영어 읽기를 바로잡는 텍스트 전처리기 `ko_norm`** 을 직접 만들었습니다.

## 핵심: `ko_norm` 전처리

MeloTTS로 문장 8개를 읽혀 보니 숫자와 영어에서 어색한 부분이 나왔습니다.
모델에 넣기 전에 텍스트를 한글 발음으로 바꾸는 방식으로 해결했습니다.

| 문제 | 원문 | 전처리 전 (모델 출력) | `ko_norm` 적용 후 |
| --- | --- | --- | --- |
| 단위에 따라 읽는 법이 다름 | 커피를 3잔 | "삼 잔" | 세 잔 |
| 천 단위 쉼표를 문장 쉼표로 읽음 | 1,250원 | "일, 이백오십 원" | 천이백오십 원 |
| 영어 약어를 못 읽음 | GPU, VRAM, AI | 뭉개지거나 이상하게 들림 | 지피유, 브이램, 에이아이 |
| 숫자 + 단위 | 16GB | 이상하게 들림 | 십육 기가바이트 |

**처리 규칙**

1. 숫자 속 천 단위 쉼표 제거: `1,250` → `1250`
2. 숫자 뒤 단위를 한글로: `16GB` → `16 기가바이트` (GB·MB·kg·km·% 등)
3. 사전에 등록한 단어 변환: `fine-tuning` → 파인튜닝, `Python` → 파이썬
4. 사전에 없는 대문자 약어는 한 글자씩: `TTS` → 티티에스
5. 숫자 읽기
   - 잔·시·개·명·살·마리·번 등 앞에서는 고유어: 3잔 → 세 잔, 20살 → 스무 살, 21명 → 스물한 명
   - 그 외에는 한자어: 1250 → 천이백오십, 10000 → 만
   - 예외: 3개월 → 삼 개월, 6월·10월 → 유월·시월, 1번째 → 첫 번째, 3.5 → 삼 점 오

```python
from ko_norm import normalize

normalize("2026년 11월 29일 오후 3시 45분, 1,250원짜리 커피를 3잔 샀다.")
# '이천이십육 년 십일 월 이십구 일 오후 세 시 사십오 분, 천이백오십 원짜리 커피를 세 잔 샀다.'
```

외부 의존성 없는 순수 Python 파일 하나라서 다른 한국어 TTS 모델에도 그대로 쓸 수 있습니다.

**한계**: `1번`처럼 고유어·한자어 모두 가능한 경우는 고유어(한 번)로 읽습니다. 사전에 없는 소문자 영어 단어는 그대로 둡니다(`WORDS` 사전에 추가하면 됩니다).

## Koon Studio: 타입캐스트 같은 로컬 보이스 스튜디오

여러 캐릭터 목소리 중에서 고르고, 대본을 줄마다 다른 목소리로 읽혀 한 파일로 내보내는 로컬 웹앱입니다. 생성은 Mac CPU에서 XTTS-v2로 하고, 입력한 대사는 외부로 나가지 않습니다.

```bash
./studio/run.sh        # 처음 한 번은 가상환경 설치와 캐릭터 등록까지 자동으로 합니다
# → http://127.0.0.1:7860
```

- **캐릭터 갤러리**: 이름, 성별, 특징 태그, 출처로 찾고 ▶로 샘플을 들어 볼 수 있습니다.
- **대본 편집기**
  - 줄마다 캐릭터, 속도, 자연스러움을 정합니다. `⌘+Enter`로 그 줄을 생성합니다.
  - 전체 생성, 이어 듣기, 한 파일로 내보내기를 지원합니다.
- **저장한 대사**: 자주 쓰는 대사를 저장해 두고 골라 넣습니다.
- **생성 속도**: M5 Pro CPU 기준으로 6.5초짜리 음성을 약 3.3초에 만듭니다. 첫 실행 때 모델을 불러오는 데는 1분 정도 걸립니다.

**캐릭터 출처**: `python -m studio.build_voices`가 아래 화자의 녹음에서 목소리 특징을 뽑아 `voices/`에 저장합니다.

| 출처 | 캐릭터 | 라이선스 |
| --- | --- | --- |
| [KSS](https://huggingface.co/datasets/Bingsu/KSS_Dataset) | 여성 성우 1명 | CC BY-NC-SA 4.0 |
| [Zeroth-Korean](https://huggingface.co/datasets/kresnik/zeroth_korean) | 한국인 화자 24명(성별은 음높이로 추정) | CC BY 4.0 |
| XTTS-v2 내장 | 남녀 8명 | Coqui Public Model License |

**학습된 목소리 (Kaggle 파인튜닝)**: KSS와 Zeroth 화자 27명의 녹음 7,358개로 XTTS-v2의 GPT를 Kaggle T4에서 2 epoch 동안 파인튜닝했습니다(3,648스텝, 평가 손실 2.43 → 2.38). 모델 하나로 KSS와 Zeroth 캐릭터 25명의 "학습됨" 버전을 만들고, 갤러리의 "학습됨" 필터로 고를 수 있습니다.

```bash
# Kaggle (GPU T4, KSS 데이터셋을 Input으로 추가): 학습된 GPT 가중치만 ft/gpt_ko.pt(약 880MB)로 내보냅니다
python scripts/xtts_finetune.py --out /kaggle/working/ft --kss-max 4000 --zeroth-max 4000 --epochs 2 --batch 4
# Mac: 받은 파일을 등록하면 학습된 목소리 캐릭터가 추가됩니다
.venv/bin/python -m studio.import_finetuned --gpt ~/Downloads/gpt_ko.pt --model-id ko_v1
```

- 캐릭터 이름은 자동으로 붙입니다. `voices/overrides.json`에 `{"zeroth_104": {"name": "철수", "tags": ["친근한"]}}`처럼 쓰면 바꿀 수 있습니다.
- 실제 사람의 목소리 데이터라서 `voices/`와 생성 결과(`studio/outputs/`)는 저장소에 올리지 않습니다. 비상업 용도로만 쓰고, 실존 인물이 한 말처럼 공개하지 마세요.

## 결과 샘플

`samples/` 폴더의 wav 파일을 받아서 들어볼 수 있습니다. 문장 목록은 [`sentences.txt`](sentences.txt)에 있습니다.

| # | 확인하려는 것 | 전처리 전 | `ko_norm` 적용 후 |
| --- | --- | --- | --- |
| 1 | 음운 규칙 (굳이, 같이, 밭이) | [01.wav](samples/melotts/01.wav) | |
| 2 | 비음화·유음화 (신라, 국물, 협력) | [02.wav](samples/melotts/02.wav) | |
| 3 | 숫자·단위 | [03.wav](samples/melotts/03.wav) | [03.wav](samples/melotts_ko_norm/03.wav) |
| 4 | 영어 약어 | [04.wav](samples/melotts/04.wav) | [04.wav](samples/melotts_ko_norm/04.wav) |
| 5 | 잰말놀이 (간장 공장) | [05.wav](samples/melotts/05.wav) | |
| 6 | 잰말놀이 (경찰청 철창살) | [06.wav](samples/melotts/06.wav) | |
| 7 | 억양 (물음표) | [07.wav](samples/melotts/07.wav) | |
| 8 | 긴 문장 | [08.wav](samples/melotts/08.wav) | |

3·4번 외에는 숫자와 영어가 없어서 전처리 전후 결과가 같습니다.

## 폴더 구조

```
Koon_TTS/
├── ko_norm.py                  # 한국어 텍스트 전처리기 (숫자·영어 → 한글 발음)
├── sentences.txt               # 테스트 문장 8개
├── studio/                     # Koon Studio 로컬 웹앱
│   ├── run.sh                  # 설치 → 캐릭터 등록 → 서버 실행
│   ├── build_voices.py         # 공개 데이터셋 화자 → 캐릭터(목소리 특징) 등록
│   ├── engine.py               # XTTS 생성 엔진 (문장 나누기, ko_norm 적용)
│   ├── server.py               # FastAPI 서버 (127.0.0.1:7860)
│   └── static/                 # 화면 (HTML/CSS/JS)
├── scripts/
│   ├── melotts_gen.py          # MeloTTS 일괄 생성 (CPU)
│   ├── xtts_gen.py             # XTTS-v2 생성, 목소리 복제 (GPU)
│   └── xtts_voices.py          # Kaggle에서 여러 화자를 한꺼번에 복제해 비교
├── notebooks/
│   ├── korean-tts-melotts.ipynb
│   └── korean-tts-xtts.ipynb
├── tests/test_ko_norm.py       # 단위 테스트 (python -m unittest discover -s tests)
├── samples/
│   ├── melotts/                # MeloTTS 원본 출력 01~08
│   └── melotts_ko_norm/        # 전처리 적용 후 03, 04
└── docs/kaggle-guide.md        # Kaggle 설정 가이드 (작업 중 정리한 문서)
```

## 실행 방법 (Kaggle)

1. Kaggle에서 휴대폰 인증을 하고(GPU·인터넷 사용에 필요) 새 노트북을 만듭니다.
2. `notebooks/`의 노트북을 File → Import Notebook으로 가져옵니다.
3. 노트북 맨 위에 적힌 대로 Session options를 설정합니다.
4. Run All을 누릅니다. 노트북이 이 저장소에서 `ko_norm.py`와 스크립트를 내려받아 실행합니다.

| | MeloTTS | XTTS-v2 |
| --- | --- | --- |
| 노트북 | `korean-tts-melotts.ipynb` | `korean-tts-xtts.ipynb` |
| 가속기 | None (CPU) | GPU T4 x2 |
| Python | 3.10 (uv 가상환경) | 3.11 (uv 가상환경) |
| 주요 버전 | torch 2.5.1 (CPU), torchaudio 2.5.1 | torch 2.7.1, torchaudio 2.7.1, coqui-tts 0.28.0, transformers 4.x |
| 환경 설치 시간 | 약 1분 30초 | 몇 분 |

## 트러블슈팅 기록

Kaggle에서 실제로 부딪힌 문제와 해결 방법입니다.

| 문제 | 원인 | 해결 |
| --- | --- | --- |
| MeloTTS 설치 실패 (`fugashi`, `python-mecab-ko` 빌드 오류) | Kaggle 기본 Python이 3.13인데, MeloTTS 의존성은 3.9~3.10 시절 버전으로 고정돼 있음 | `uv`로 Python 3.10 가상환경을 따로 만들어 실행 |
| `No module named 'pkg_resources'` | uv 가상환경에는 setuptools가 기본으로 없음 | `setuptools<70` 설치 |
| `libtorchaudio.so: undefined symbol` | torch와 torchaudio 버전 불일치 | 둘을 같은 버전으로 고정 |
| XTTS `No module named 'six'` | coqui-tts 의존성 누락 | `six` 추가 설치 |
| XTTS `cannot import name 'TransformGetItemToIndex'` | 최신 transformers가 torch 2.6 이상을 요구 | torch 2.7.1로 올림 |
| XTTS `'NoneType' object has no attribute 'get_seq_length'` | coqui-tts가 transformers 상한을 두지 않아 5.x가 설치됨 | `transformers>=4.57,<5`로 고정 |
| 가상환경을 Persistence로 보관하면 `Permission denied` | Kaggle "Files only" 보관 시 실행 권한이 사라지고, 3.8GB 동기화에 15분 이상 걸림 | 가상환경은 `/tmp`에 두고 매 세션 재설치, 결과물만 보관 |
| 셀 실행 시 `IndentationError` | Kaggle 편집기가 줄을 자동으로 들여씀 | 셸 명령과 파이썬 코드를 다른 셀로 분리 |

## 진행 상황

- [x] MeloTTS 한국어 음성 생성 (Kaggle CPU)
- [x] `ko_norm` 전처리기 구현 및 테스트
- [x] XTTS-v2 환경 구성, 내장 화자로 한국어 생성 확인 (Kaggle GPU)
- [ ] 내 목소리(6~10초 녹음)로 XTTS-v2 목소리 복제
- [ ] MeloTTS vs XTTS-v2 비교
- [ ] (선택) Gradio 데모, KSS 데이터셋 파인튜닝

## 라이선스 참고

- 사용한 모델과 데이터는 각자의 라이선스를 따릅니다.
  - [MeloTTS](https://github.com/myshell-ai/MeloTTS): MIT
  - [XTTS-v2](https://huggingface.co/coqui/XTTS-v2): Coqui Public Model License (비상업용)
  - KSS 데이터셋: CC BY-NC-SA 4.0 (비상업용)
- `samples/`의 음성은 MeloTTS 기본 한국어 화자로 생성했습니다.
- 이 저장소의 코드(`ko_norm.py`, `scripts/`, `notebooks/`, `tests/`)는 [MIT 라이선스](LICENSE)를 따릅니다. 모델 가중치와 샘플 음성에는 위 모델 라이선스가 적용됩니다.
