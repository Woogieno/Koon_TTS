# Koon Studio 1단계 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 공개 데이터셋 화자와 XTTS 내장 화자로 캐릭터를 만들고, 대본을 줄마다 다른 캐릭터로 합성하는 로컬 웹 플랫폼을 만든다.

**Architecture:** `studio/` 패키지에 다음을 둔다.
- 캐릭터 등록 스크립트(참고 음성 → latent)
- 생성 엔진(XTTS, CPU)
- FastAPI 서버
- 빌드 없는 정적 화면

엔진은 `synthesize()` 하나로 감싸서 나중에 파인튜닝 목소리(B)나 원격 GPU(C)로 바꿀 수 있게 한다.

**Tech Stack:** Python 3.11 (uv venv), torch 2.7.1, coqui-tts 0.28.0, transformers>=4.57,<5, FastAPI, uvicorn, pyarrow, soundfile, numpy, 바닐라 HTML/CSS/JS

**Spec:** `docs/superpowers/specs/2026-12-18-voice-studio-design.md`

2단계(Kaggle 파인튜닝)는 독립된 작업이라, 1단계가 동작한 뒤 별도 계획으로 쓴다.

## Global Constraints

- 서버는 `127.0.0.1:7860`에서만 연다.
- 대사는 최대 500자다. 조각 나누기 기준은 90자, 조각 사이 무음은 0.25초다.
- 출력 샘플레이트는 24000Hz다.
- 기본값은 temperature 0.5, speed 1.0이다. 내보내기 줄 간격 기본값은 0.4초다.
- `voices/`, `studio/outputs/`, `.venv/`는 git에 올리지 않는다.
- 모델과 데이터셋을 받을 때 외에는 외부 네트워크 호출을 하지 않는다.
- 화면 문구는 한국어로 쓴다.

## Review Focus

1. **정규화 후 빈 조각만 남는 대사**("...", "!!!", 공백만): 400과 "읽을 글자가 없어요"를 돌려준다. 엔진을 호출하지 않는다. (Task 1, Task 4 테스트)
2. **문장 부호 없이 90자를 넘는 대사, 공백 없이 90자를 넘는 덩어리**: 공백에서 나누고, 그래도 길면 90자에서 강제로 자른다. 모든 조각은 90자 이하다. (Task 1 테스트)
3. **`voices/voices.json`이 없을 때(캐릭터 등록 전 첫 실행)**: 서버는 켜지고 `/api/voices`는 빈 목록을 준다. 화면에는 등록 방법 안내가 나온다. (Task 2, Task 4 테스트)
4. **내보내기에 사라진 결과 id가 섞일 때**(서버 재시작 후 outputs 삭제 등): 404와 빠진 id 목록을 돌려준다. (Task 4 테스트)
5. **id나 key에 경로 문자가 들어올 때**(`../`): 400을 돌려준다. outputs와 samples 밖의 파일은 읽지 않는다. (Task 4 테스트)

---

### Task 0: 환경과 모델 로드 확인

**Files:**
- Create: `studio/__init__.py`, `studio/requirements.txt`, `studio/run.sh`
- Modify: `.gitignore`

- [ ] **Step 1: `.gitignore`에 추가**: `voices/`, `studio/outputs/`, `studio/lines.json`
- [ ] **Step 2: `studio/requirements.txt` 작성**: torch==2.7.1, torchaudio==2.7.1, coqui-tts==0.28.0, `transformers>=4.57,<5`, six, fastapi, uvicorn, pyarrow, soundfile, numpy, httpx(테스트용)
- [ ] **Step 3: 가상환경 만들기**: `uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r studio/requirements.txt`
- [ ] **Step 4: 모델 로드와 생성 시간 확인**
  - 내장 화자 "Ana Florence"로 한 문장을 CPU에서 생성한다.
  - 걸린 시간을 기록한다.
  - 기대 결과: wav가 생성되고, 몇 초~수십 초가 걸린다.
- [ ] **Step 5: 커밋**

### Task 1: 문장 나누기 (`studio/textsplit.py`)

**Interfaces:**
- Produces: `split_text(text: str, limit: int = 90) -> list[str]`
  - 빈 조각과 문장 부호만 있는 조각은 뺀다.

- [ ] **Step 1: 실패하는 테스트 작성** (`tests/test_textsplit.py`)
  - `split_text("안녕. 반가워요? 네!") == ["안녕.", "반가워요?", "네!"]`
  - 줄바꿈도 경계로 쓴다: `split_text("가\n나") == ["가", "나"]`
  - 쉼표나 공백 없이 200자인 문자열: 모든 조각이 90자 이하이고, 이어 붙이면 원문과 같다.
  - 쉼표가 있는 120자 문장은 쉼표 뒤에서 나뉜다.
  - `split_text("... !!!   ") == []`
- [ ] **Step 2: 실행해서 실패 확인**: `.venv/bin/python -m pytest tests/test_textsplit.py -q`
- [ ] **Step 3: 구현**
  - `(?<=[.?!])\s+|\n`로 1차 분할한다.
  - 90자를 넘으면 쉼표, 공백, 강제 자르기 순서로 다시 나눈다.
  - 한글, 영문, 숫자가 하나도 없는 조각은 버린다.
- [ ] **Step 4: 통과 확인 후 커밋**

### Task 2: 캐릭터 목록 (`studio/voices.py`)

**Interfaces:**
- Produces:
  - `@dataclass Voice(key, name, gender, tags: list[str], group, license, type, sample)`
  - `load_voices(root: Path) -> dict[str, Voice]`
    - `root/voices.json`이 없으면 `{}`를 돌려준다.
    - `type`이 `latent`나 `finetuned`가 아니면 건너뛴다.
    - `root/overrides.json`의 `name`, `tags`, `gender`로 덮어쓴다.
  - `estimate_gender(f0_median_hz: float) -> str`
    - 165Hz 미만이면 `"male"`, 그 외에는 `"female"`, 값이 0이거나 NaN이면 `"unknown"`
  - `voice_tags(f0_median_hz: float, gender: str) -> list[str]`
    - 남성: 120Hz 미만이면 "낮은 목소리", 145Hz 초과면 "밝은 목소리", 그 사이는 "차분한 목소리"
    - 여성: 200Hz 미만이면 "차분한 목소리", 240Hz 초과면 "밝은 목소리", 그 사이는 "또렷한 목소리"

- [ ] **Step 1: 실패하는 테스트** (`tests/test_voices.py`)
  - `load_voices`
    - 빈 폴더는 `{}`
    - `type: "foo"` 항목은 빠진다.
    - overrides의 `name`이 반영된다.
  - `estimate_gender`: 110은 male, 220은 female, 0은 unknown
  - `voice_tags`: 110, male은 `["낮은 목소리"]`
- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인 후 커밋**

### Task 3: 생성 엔진 (`studio/engine.py`)

**Interfaces:**
- Consumes: `split_text`, `Voice`, `ko_norm.normalize`
- Produces:
  - `class EmptyTextError(ValueError)`
  - `class LocalXttsEngine`
    - `__init__(voices_root: Path, device: str = "cpu", model=None)`: `model`을 넘기면 XTTS를 불러오지 않는다(테스트용).
    - `synthesize(voice: Voice, text: str, speed: float = 1.0, temperature: float = 0.5) -> tuple[np.ndarray, int, str]`: 반환값은 (wav, 24000, 정규화된 문장)
    - `latent(voice) -> (gpt_cond_latent, speaker_embedding)`: `voices_root/<key>.pt`를 읽어 캐시한다.
  - `type == "finetuned"`는 `NotImplementedError("2단계에서 지원")`를 던진다.

- [ ] **Step 1: 실패하는 테스트** (`tests/test_engine.py`)
  - 가짜 모델의 `inference()`는 조각마다 길이 2400인 0.1 배열을 돌려주고, 받은 text를 기록한다.
  - "커피 3잔. 좋아요!"를 넣으면 inference가 2번 불리고, 첫 text는 "커피 세 잔."이다.
  - wav 길이는 2400×2 + 0.25×24000 = 10800이다.
  - "!!!"는 `EmptyTextError`를 던진다.
- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현**
  - 실제 모델: `TTS("tts_models/multilingual/multi-dataset/xtts_v2").synthesizer.tts_model`
  - `torch.load(..., map_location=device)`로 latent를 읽는다.
  - `inference(chunk, "ko", gpt, emb, temperature=..., speed=...)`를 부른다.
- [ ] **Step 4: 통과 확인 후 커밋**

### Task 4: 서버 (`studio/server.py`)

**Interfaces:**
- Consumes: `load_voices`, `LocalXttsEngine`, `EmptyTextError`
- Produces:
  - `create_app(voices_root: Path, outputs: Path, lines_path: Path, engine) -> FastAPI`
  - 모듈 실행 `python -m studio.server`: 실제 엔진으로 `127.0.0.1:7860`에서 연다.
  - 엔드포인트와 응답은 spec 3절을 따른다.
  - id는 `uuid4().hex[:12]`이고 `^[0-9a-f]{12}$`로 검사한다.
  - key는 `^[a-z0-9_]+$`로 검사한다.

- [ ] **Step 1: 실패하는 테스트** (`tests/test_server.py`, TestClient, 가짜 엔진)
  - `GET /api/voices`
    - voices.json이 없으면 `[]`
    - 있으면 key, name, gender, tags, group, sample url을 담은 목록
  - `POST /api/tts`
    - 정상: 200, `{id, normalized, url, seconds, duration}`, `outputs/<id>.wav`가 생긴다.
    - 없는 voice: 404
    - 빈 text나 501자: 400
    - 엔진이 `EmptyTextError`를 던지면: 400, `detail == "읽을 글자가 없어요"`
  - `POST /api/export`
    - id 2개를 넣으면 audio/wav를 주고, 길이는 두 결과 합 + 0.4초다.
    - 없는 id가 섞이면 404이고 detail에 그 id가 들어 있다.
    - `"../x"`는 400
  - `GET /voices/samples/..%2Fvoices.json`: 400 또는 404이고, 파일 내용이 새지 않는다.
  - `/api/lines`
    - POST `{text}`는 `{id, text}`를 돌려준다.
    - GET 목록에 그 대사가 있다.
    - DELETE 후에는 사라진다.
- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현**
  - 생성은 `threading.Lock`으로 감싼다.
  - `/api/tts`는 동기 함수(def)로 써서 스레드풀에서 돌게 한다.
  - `/`에는 `studio/static/`을 mount한다.
- [ ] **Step 4: 통과 확인 후 커밋**

### Task 5: 캐릭터 등록 (`studio/build_voices.py`)

**Interfaces:**
- Consumes: `estimate_gender`, `voice_tags`, XTTS 모델(`get_conditioning_latents`, `speaker_manager.speakers`)
- Produces: `voices/<key>.pt`, `voices/samples/<key>.wav`, `voices/voices.json`
  - key 형식: `kss_f`, `zeroth_<spk>`, `xtts_<m|f>_<first>`
- 실행: `python -m studio.build_voices [--max-zeroth 24]`

- [ ] **Step 1: 참고 음성 받기**
  - Zeroth: `kresnik/zeroth_korean`의 `data/test-00000-of-00001.parquet`, `data/train-00000-of-00006.parquet`를 `~/.cache/koon_tts/zeroth/`에 받는다.
    - 화자별로 4~12초 클립 3개를 고른다. 최대 24명.
  - KSS: `datasets-server.huggingface.co/rows`로 앞 200행을 조회한다.
    - 5~10초 클립을 장(chapter)이 겹치지 않게 4개 고른다.
    - `~/.cache/koon_tts/kss/`에 저장한다.
- [ ] **Step 2: latent와 샘플 만들기**
  - 화자마다 `get_conditioning_latents(gpt_cond_len=30, gpt_cond_chunk_len=4, max_ref_length=30)`로 latent를 뽑는다.
  - 샘플 문장 "안녕하세요, 저는 {name}이에요. 오늘 오후 3시에 커피를 2잔 마셨어요."를 생성한다.
  - `.pt`가 이미 있는 key는 건너뛴다.
- [ ] **Step 3: 성별, 태그, 이름 붙이기**
  - F0 중앙값은 `librosa.pyin`으로 잰다(librosa는 coqui-tts 의존성). 범위는 65~400Hz이고, 참고 클립을 이어 붙여 잰다.
  - 내장 화자의 성별은 목록에서 정한 값을 쓴다.
  - 이름 풀
    - 남성: 민준, 도윤, 시우, 하준, 지호, 준서, 건우, 현우, 우진, 선우, 서준, 연우, 유준, 정우, 승현, 지훈
    - 여성: 서연, 하은, 지우, 서윤, 민서, 하린, 지아, 수아, 채원, 지유, 윤서, 다은, 예린, 소율, 나은, 유나
    - key 순서대로 겹치지 않게 붙인다.
  - KSS 이름은 "KSS 성우", 내장 화자는 원래 이름을 쓴다(예: "Damien").
- [ ] **Step 4: 실행 확인**
  - 기대 결과: `voices.json`에 30개 이상의 항목이 생긴다.
  - 그중 Zeroth 항목은 male과 female이 모두 1개 이상이다.
- [ ] **Step 5: 커밋**

### Task 6: 화면 (`studio/static/index.html`, `app.css`, `app.js`)

**Interfaces:**
- Consumes: Task 4 API

- [ ] **Step 1: 캐릭터 갤러리**
  - 카드에는 이니셜 아바타(성별 색), 이름, 태그, 그룹 배지, ▶ 샘플이 있다.
  - 검색(이름, 태그), 성별 필터, 출처 필터가 있다.
  - 카드를 클릭하면 선택한 줄에 그 캐릭터가 들어간다.
- [ ] **Step 2: 대본 편집기**
  - 줄마다 캐릭터 선택, 텍스트(500자 카운터), 속도(0.7~1.5), 자연스러움(0.1~1.0), 생성 버튼, 플레이어, 상태가 있다.
  - 줄 추가, 삭제, 위아래 이동이 된다.
  - "저장한 대사"에서 고르면 선택한 줄에 채워진다. "대사 저장"도 있다.
- [ ] **Step 3: 전체 동작**
  - 전체 생성: 줄을 순서대로 하나씩 요청한다. 진행 중에는 버튼을 끈다.
  - 이어 듣기: 완료된 줄을 순서대로 재생한다.
  - ⬇: `/api/export`로 합친 wav를 받는다.
  - 대본은 localStorage에 저장한다. 읽기와 쓰기는 try/catch로 감싼다.
  - 캐릭터가 0개면 "`./studio/run.sh`가 캐릭터를 등록하는 중이거나 아직 등록 전이에요"라는 안내를 띄운다.
- [ ] **Step 4: 브라우저 확인**
  - 서버를 켜고 Chrome에서 2줄을 서로 다른 캐릭터로 생성, 재생, 내보내기 해 본다.
  - 라이트·다크 모드와 좁은 폭에서 스크린샷으로 확인한다.
- [ ] **Step 5: 커밋**

### Task 7: 실행 스크립트와 문서

- [ ] **Step 1: `studio/run.sh` 완성**
  1. venv가 없으면 만든다.
  2. `voices/voices.json`이 없으면 `build_voices`를 돌린다.
  3. `COQUI_TOS_AGREED=1 python -m studio.server`를 실행한다.
  4. `open http://127.0.0.1:7860`
- [ ] **Step 2: README에 "Koon Studio" 절 추가**: 실행 방법, 캐릭터 출처와 라이선스, 이름 바꾸기(overrides.json)
- [ ] **Step 3: 전체 테스트 실행**: `.venv/bin/python -m pytest -q`. 기대 결과는 전부 통과다.
- [ ] **Step 4: 커밋**
