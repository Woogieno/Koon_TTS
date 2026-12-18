# 보이스 스튜디오 설계 (2026-12-18)

## 의도

Kaggle에서 만든 목소리들(KSS, Zeroth-Korean 24명, XTTS 내장 7명)을 골라서, 직접 입력하거나 저장해 둔 대사를 그 목소리로 바로 들어 보는 **개인용 로컬 사이트**. 지금은 사용자 혼자 쓴다.

## 목표

- 목소리 목록에서 하나를 고르고, 미리듣기 샘플로 어떤 목소리인지 확인할 수 있다.
- 대사를 직접 입력하거나, 저장해 둔 대사 목록에서 골라 넣을 수 있다. 입력한 대사를 목록에 저장할 수 있다.
- 생성 버튼을 누르면 몇 초~십몇 초 안에 음성이 나오고 바로 재생된다.
- 이번 실행에서 만든 결과가 기록으로 쌓이고, 다시 듣거나 wav로 내려받을 수 있다.
- Kaggle 세션 없이 Mac만으로 언제든 쓸 수 있다.

## 하지 않는 것

- 외부 공개 배포, 로그인, 여러 사용자 동시 사용
- 파인튜닝 (B안, 나중에 목소리를 고른 뒤 별도로 진행)
- 모바일 최적화

## 실패로 보는 것

- 입력한 대사나 목소리 데이터가 외부 서비스로 나가는 것 (모델 최초 다운로드 외에는 네트워크를 쓰지 않음)
- 실제 사람(Zeroth 자원봉사자, KSS 성우)의 목소리 데이터를 공개 저장소에 올리는 것

## 제약

- XTTS-v2: Coqui Public Model License (비상업용). KSS: CC BY-NC-SA 4.0. Zeroth: CC BY 4.0.
- Mac: Apple M5 Pro, 메모리 48GB. GPU(CUDA) 없음 → CPU로 생성.
- XTTS 한국어는 한 번에 넣을 수 있는 글자 수 제한(약 95자)이 있다.
- Kaggle 편집기 특성: 자동 들여쓰기, 긴 입력 시 탭 멈춤 → 스크립트는 gzip+base64로 옮긴다.

## 방법 비교

| | 내용 | 장단점 |
| --- | --- | --- |
| **A (선택)** | Kaggle에서 목소리 특징(latent)만 뽑아 파일로 받고, Mac에서 XTTS로 생성하는 로컬 사이트 | 무료, 항상 사용 가능. 첫 실행 때 모델 약 1.8GB 다운로드, CPU라 생성이 느림 |
| B | A + 마음에 드는 목소리 1~2개를 Kaggle GPU로 파인튜닝 | 목소리가 더 비슷해짐. 화자당 1시간 이상, 모델 1.8GB씩. A 다음 단계로 미룸 |
| C | Kaggle GPU에서 생성, Mac은 화면만 | 빠르지만 세션이 켜져 있을 때만 동작하고 외부 접속 우회가 필요해 Kaggle 규칙에 걸릴 수 있음 |

사용자가 A를 골랐다. 사이트 구조를 그대로 두고 B에서 만든 목소리를 목록에 추가할 수 있게 만든다.

## 설계

### 1. Kaggle: 목소리 내보내기

- `scripts/xtts_voices.py`가 목소리마다 샘플 wav를 만들 때, 같은 latent를 `voices/<key>.pt`로도 저장한다.
  - 내용: `{"gpt_cond_latent": Tensor, "speaker_embedding": Tensor}` (CPU 텐서, `torch.save`)
- `voices/voices.json`: 목소리 목록
  - 필드: `key`, `label`, `group`(KSS / Zeroth-Korean / XTTS 내장), `gender`(male / female / unknown), `license`, `ref_clips`, `sample`
- 샘플 wav는 `voices/samples/<key>.wav`로 함께 넣는다.
- 결과를 `/kaggle/working/voices_export.zip`으로 묶는다. 예상 크기 10MB 안팎.
- 노트북에서 스크립트를 다시 돌려 만들고, Chrome으로 Kaggle Output에서 zip을 내려받아 `Koon_TTS/voices/`에 푼다.

### 2. Mac 환경

- `uv`로 Python 3.11 가상환경 `Koon_TTS/.venv`를 만든다.
- 버전은 Kaggle과 맞춘다: torch 2.7.1, torchaudio 2.7.1, coqui-tts 0.28.0, `transformers>=4.57,<5`, six. 추가로 fastapi, uvicorn.
- `COQUI_TOS_AGREED=1`. 모델은 첫 실행 때 coqui 기본 위치로 받는다.
- 기본 장치는 CPU. 환경 변수 `DEVICE=mps`로 바꿔 볼 수 있지만, 동작을 보장하지는 않는다.

### 3. 서버 (`app/server.py`, FastAPI)

- `127.0.0.1:7860`에서만 연다.
- 시작할 때 XTTS 모델과 `voices/*.pt`를 메모리에 올린다.
- 모델은 하나라서 생성 요청은 잠금(lock)으로 한 번에 하나씩 처리한다.
- API
  - `GET /`: 화면 (`app/static/index.html`)
  - `GET /api/voices`: `voices.json` 내용
  - `GET /voices/samples/<key>.wav`: 미리듣기
  - `GET /api/lines`, `POST /api/lines`, `DELETE /api/lines/<id>`: 저장한 대사 목록 (`app/lines.json`)
  - `POST /api/tts` `{voice, text, speed?, temperature?}`
    - 응답: `{id, normalized, url, seconds}`
    - 결과는 `app/outputs/<id>.wav`에 저장한다.
- 생성 과정
  1. `ko_norm.normalize`를 적용한다.
  2. 문장 부호(. ? ! 줄바꿈) 기준으로 나누고, 90자를 넘는 문장은 쉼표나 공백에서 다시 나눈다.
  3. 조각마다 `model.inference`를 돌린다.
  4. 조각 사이에 0.25초 무음을 넣어 이어 붙이고 24kHz wav로 저장한다.
- 오류 처리
  - 없는 목소리: 404
  - 빈 대사, 또는 500자를 넘는 대사: 400
- 기본값: temperature 0.5, speed 1.0

### 4. 화면 (`app/static/index.html`, 빌드 없는 HTML+JS 한 파일)

```
┌ 보이스 스튜디오 ───────────────────────────────────────────┐
│ 목소리                      │ 대사                          │
│ [검색____]                  │ 저장한 대사 ▾ [인사] [뉴스] … │
│ ▸ KSS                       │ ┌───────────────────────────┐ │
│   ● KSS 여성 성우   ▶       │ │ 오늘 오후 3시에 만나요.    │ │
│ ▸ Zeroth-Korean (24)        │ └───────────────────────────┘ │
│   ○ 화자 104        ▶       │ 0/500자   [대사 저장]         │
│   ○ 화자 105        ▶       │ 속도 ─●─  자연스러움 ─●─      │
│ ▸ XTTS 내장 (7)             │ [ 생성하기 ]  생성 중… 6초    │
│   ○ Damien (남)     ▶       │ ▶ ━━━━━━━━━━  00:04  ⬇       │
│                             │ 변환된 문장: 오늘 오후 세 시에… │
├─────────────────────────────┴──────────────────────────────┤
│ 기록: [▶ 화자 104 | 오늘 오후 3시에… | ⬇] [▶ KSS | …]       │
└────────────────────────────────────────────────────────────┘
```

- 왼쪽: 그룹별 목소리 목록. 라디오 버튼으로 고르고, ▶로 샘플을 듣는다.
- 오른쪽: 저장한 대사 칩(누르면 입력창에 채움), 입력창, 생성 버튼, 결과 플레이어, `ko_norm`으로 변환된 문장.
- 아래: 기록. 목소리, 대사, 재생, 내려받기. 기록은 그 브라우저에만 남는다(localStorage). wav 파일은 `app/outputs/`에 남는다.
- 다크 모드는 시스템 설정을 따른다.

### 5. 실행

- `app/run.sh`: 가상환경이 없으면 만들고, 서버를 켠 뒤 브라우저로 `http://127.0.0.1:7860`을 연다.

### 6. 저장소

- 코드(`app/`, 수정한 `scripts/xtts_voices.py`)는 Koon_TTS에 커밋한다.
- `voices/`, `app/outputs/`, `.venv/`는 `.gitignore`에 넣어 올리지 않는다. 실제 사람 목소리 데이터이기 때문이다.
- README에 실행 방법을 추가한다.

### 7. 테스트

- 단위 테스트
  - 문장 나누기: 90자 제한, 문장 부호, 빈 조각
  - `/api/voices`, `/api/lines` 동작
  - `/api/tts` 입력 검증 (모델은 가짜로 바꿔서)
- 직접 확인: 실제 모델로 목소리 3개(KSS, Zeroth 1명, 내장 1명)를 생성해 보고 걸린 시간을 잰다.

## 나중 확장 (B, C)

사용자가 나중에 B나 C로 갈 수도 있다고 했다. 지금 구조에서 두 가지만 지켜 두면 갈아타기 쉽다.

- **생성 엔진을 한곳에 모은다.** 서버는 `engine.synthesize(voice, text, speed, temperature) -> (wav, sr)` 하나만 부른다.
  - 지금 구현: `LocalXttsEngine` (Mac CPU)
  - C로 갈 때: 같은 인터페이스로 원격 GPU를 부르는 엔진을 추가하고, 환경 변수로 고른다. 화면과 API는 바뀌지 않는다.
- **목소리마다 종류를 둔다.** `voices.json` 항목에 `type`을 둔다.
  - 지금은 `latent`(목소리 특징 파일)만 있다.
  - B에서 파인튜닝한 목소리는 `type: "finetuned"`와 모델 경로를 갖는다. 엔진이 종류에 따라 필요한 모델을 불러온다.
  - 이번에는 `latent`만 구현하고, 모르는 `type`은 목록에서 건너뛴다.

## 만드는 사람에게 맡기는 것

- 화면 세부 스타일(색, 여백, 글꼴)
- 대사 목록 기본값 몇 개(인사, 숫자·영어 섞인 문장, 긴 문장)
- MPS가 실제로 빨라지는지 확인하고, 빨라지면 기본값으로 바꿀지
