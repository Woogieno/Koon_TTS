# Kaggle GPU로 TTS 사이드 프로젝트 하기

작성일: 2026-11-24 (Claude Docs에서 작성한 가이드 문서를 Markdown으로 옮긴 것)

## 개요

Kaggle 노트북의 무료 GPU 할당량으로 TTS 사이드 프로젝트를 충분히 진행할 수 있다. 돈을 내고 빌리는 방식이 아니라, 매주 주어지는 무료 시간을 쓰는 방식이다.

| 항목 | 내용 |
| --- | --- |
| GPU | T4 x2 또는 P100 중 선택 |
| 주간 할당량 | 약 30시간 (계정 설정에서 남은 시간 확인) |
| 세션 길이 | 최대 약 12시간 |
| 사전 조건 | GPU와 인터넷 사용에 휴대폰 인증 필요 |
| 데이터 | KSS(Korean Single Speaker) 데이터셋이 Kaggle에 있어 Add Input으로 바로 연결 가능 |

수치는 기억에 기반한 대략치이며, 정책이 바뀔 수 있다.

## 시작 순서

1. Kaggle에 가입하고 휴대폰 인증을 끝낸다.
2. New Notebook을 만들고, 오른쪽 Settings에서 Accelerator를 GPU T4 x2로, Internet을 On으로 바꾼다.
3. 첫 셀에서 필요한 패키지를 pip로 설치한다 (아래 코드 셀 참고).
4. 결과 wav 파일을 /kaggle/working에 저장하면 오른쪽 Output 패널에서 바로 들어볼 수 있다.
5. 끝나면 세션을 꺼서 할당량을 아낀다.

## 단계별 적합도

추론(1·2단계)은 Kaggle에서 무리 없이 되고, 파인튜닝은 체크포인트를 관리하면 가능하다.

| 단계 | 내용 | 적합도 | 비고 |
| --- | --- | --- | --- |
| 1 | MeloTTS로 한국어 음성 생성 | 아주 좋음 | CPU 세션으로도 됨 |
| 2 | XTTS-v2로 내 목소리 복제 | 좋음 | T4 한 장으로 충분, 참조 음성 6\~10초 |
| 3 | KSS 데이터로 파인튜닝 | 가능 | 세션이 끊길 수 있어 체크포인트 저장 후 이어서 학습 |
| 확장 | Whisper → LLM → TTS 음성 대화 봇 | 데모 정도 | 실시간 마이크는 불편, Gradio share=True 링크로 테스트 |

## 코드 셀

아래 셀은 Kaggle 노트북에 그대로 붙여 넣으면 된다. 결과는 /kaggle/working에 저장된다.

### 1단계: MeloTTS

Kaggle 기본 환경은 Python 3.13이라 MeloTTS가 설치되지 않는다. 대신 uv로 Python 3.10 가상환경을 /tmp에 만들어 그 안에서 실행한다. 2026-11-29에 CPU 세션(가속기 None, 인터넷 On)에서 동작을 확인했다.

셀 1 — 환경 만들기 (몇 분 걸림):

```bash
!pip install -q uv
!uv venv /tmp/melo310 --python 3.10
!uv pip install -q --python /tmp/melo310/bin/python git+https://github.com/myshell-ai/MeloTTS.git python-mecab-ko "setuptools<70" torch==2.5.1 torchaudio==2.5.1
!/tmp/melo310/bin/python -m unidic download
```

torch와 torchaudio는 버전을 고정한다. 고정하지 않으면 두 패키지 버전이 어긋나 libtorchaudio.so를 불러오지 못하는 오류가 날 수 있다 (2026-11-29 두 번째 세션에서 발생).

셀 2 — 생성 스크립트 저장:

```python
%%writefile /tmp/gen.py
from melo.api import TTS
model = TTS(language="KR", device="cpu")
spk = model.hps.data.spk2id["KR"]
model.tts_to_file("안녕하세요, 사이드 프로젝트 첫 음성입니다.", spk, "/kaggle/working/out.wav", speed=1.0)
print("saved")
```

셀 3 — 3.10 환경에서 실행:

```bash
!/tmp/melo310/bin/python /tmp/gen.py 2>&1 | tail -n 20
```

셀 4 — 들어보기:

```python
from IPython.display import Audio
Audio(filename="/kaggle/working/out.wav")
```

셀 3과 셀 4는 따로 둔다. 한 셀에 넣으면 Kaggle 편집기가 줄을 자동으로 들여쓰는 바람에 IndentationError가 날 수 있다. /tmp의 가상환경은 세션이 끝나면 사라지므로 새 세션마다 셀 1을 다시 실행한다.

### 2단계: XTTS-v2 목소리 복제

내 목소리 녹음(6\~10초)을 비공개 Kaggle Dataset으로 올리고 노트북에 Input으로 붙인다. 경로는 자기 데이터셋 이름에 맞게 바꾼다.

```bash
!pip install coqui-tts
```

```python
from TTS.api import TTS

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
tts.tts_to_file(
    text="이건 제 목소리를 흉내 낸 음성이에요.",
    speaker_wav="/kaggle/input/my-voice/my_voice.wav",
    language="ko",
    file_path="/kaggle/working/clone.wav",
)
```

첫 실행 때 라이선스 동의를 묻는 프롬프트가 뜨면 셀 위에 `import os; os.environ["COQUI_TOS_AGREED"] = "1"`을 추가한다.

## 주의할 점

- **파일 보존**: 세션이 끝나면 파일이 사라진다. /kaggle/working에 저장한 파일만 Save Version으로 남길 수 있다. 학습 중에는 체크포인트를 이 폴더에 주기적으로 저장한다.
- **내 데이터 올리기**: 녹음 파일은 비공개 Kaggle Dataset으로 올린 뒤 노트북에 Input으로 붙인다.
- **할당량**: 노트북을 켜 두기만 해도 GPU 시간이 줄어든다. 안 쓸 때는 세션을 종료한다.
- **긴 학습**: Save & Run All(Commit)로 돌리면 브라우저를 닫아도 백그라운드에서 계속 진행된다.
- **라이선스**: XTTS-v2와 KSS 데이터셋은 모두 비상업용이다. 다른 사람 목소리를 복제할 때는 본인 동의를 받는다.

## Colab 버전 (대안)

메인 환경은 Kaggle이다. Kaggle 주간 할당량을 다 썼거나 Kaggle을 쓸 수 없을 때 Google Colab을 대안으로 쓴다. Colab은 휴대폰 인증 없이 Google 계정만 있으면 무료 T4 GPU를 쓸 수 있다.

### Kaggle과 다른 점

| 항목 | Kaggle | Colab 무료 |
| --- | --- | --- |
| GPU | T4 x2 또는 P100 | T4 1개 |
| 사용량 | 주당 약 30시간 (고정) | 공개된 한도 없음, 많이 쓰면 일시적으로 GPU가 막힘 |
| 세션 | 최대 약 12시간 | 최대 약 12시간, 입력이 없으면 더 일찍 끊김 |
| 파일 보존 | /kaggle/working + Save Version | Google Drive를 마운트해서 저장 |
| 사전 조건 | 휴대폰 인증 | 없음 |

### 시작 순서

1. colab.research.google.com에서 새 노트북을 만든다.
2. 메뉴의 런타임 → 런타임 유형 변경에서 T4 GPU를 고른다.
3. 첫 셀에서 Google Drive를 마운트해 결과와 체크포인트를 저장할 곳을 만든다.
4. 아래 코드 셀을 순서대로 실행한다.
5. 끝나면 런타임 → 런타임 연결 해제 및 삭제로 GPU를 반납한다.

### 코드 셀

Drive 마운트와 작업 폴더 만들기:

```python
from google.colab import drive
drive.mount("/content/drive")

import os
WORK = "/content/drive/MyDrive/tts-project"
os.makedirs(WORK, exist_ok=True)
```

1단계 MeloTTS:

```bash
!pip install git+https://github.com/myshell-ai/MeloTTS.git
!python -m unidic download
```

```python
from melo.api import TTS

model = TTS(language="KR", device="auto")
spk = model.hps.data.spk2id["KR"]
model.tts_to_file("안녕하세요, 사이드 프로젝트 첫 음성입니다.", spk, f"{WORK}/out.wav", speed=1.0)

from IPython.display import Audio
Audio(f"{WORK}/out.wav")
```

2단계 XTTS-v2 목소리 복제 (내 녹음 6\~10초를 Drive의 tts-project 폴더에 my\_voice.wav로 올려 둔다):

```bash
!pip install coqui-tts
```

```python
import os
os.environ["COQUI_TOS_AGREED"] = "1"

from TTS.api import TTS

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
tts.tts_to_file(
    text="이건 제 목소리를 흉내 낸 음성이에요.",
    speaker_wav=f"{WORK}/my_voice.wav",
    language="ko",
    file_path=f"{WORK}/clone.wav",
)

from IPython.display import Audio
Audio(f"{WORK}/clone.wav")
```

### Colab에서 주의할 점

- **파일 보존**: /content에 있는 파일은 런타임이 끊기면 사라진다. 결과와 체크포인트는 반드시 Drive 경로에 저장한다.
- **패키지 재설치**: 새 런타임마다 pip install을 다시 실행해야 한다.
- **KSS 데이터셋**: Kaggle 웹에서 zip을 내려받아 Drive에 올린 뒤 런타임 안에서 압축을 푼다. Drive에서 작은 파일을 수천 개 읽으면 느리다.
- **GPU 제한**: 연달아 오래 쓰면 GPU 할당이 잠시 거부될 수 있다. 추론 테스트는 짧게 끊어서 하고, 파인튜닝은 체크포인트에서 이어 학습한다.
- **로컨 다운로드**: Drive에 저장했으면 Drive 앱에서 바로 들을 수 있다.
