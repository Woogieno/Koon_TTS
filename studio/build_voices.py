"""공개 데이터셋 화자와 XTTS 내장 화자로 캐릭터를 등록한다.

실행: python -m studio.build_voices [--max-zeroth 24]
결과: voices/<key>.pt, voices/samples/<key>.wav, voices/voices.json
이미 만든 캐릭터는 건너뛰므로 다시 실행해도 안전하다.
"""
import argparse
import io
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ko_norm import normalize
from studio.engine import SAMPLE_RATE, load_xtts
from studio.voices import estimate_gender, voice_tags

ROOT = Path(__file__).resolve().parent.parent
VOICES = ROOT / "voices"
CACHE = Path.home() / ".cache" / "koon_tts"
ZEROTH = "https://huggingface.co/datasets/kresnik/zeroth_korean/resolve/main/data/"
ZEROTH_FILES = ["test-00000-of-00001.parquet", "train-00000-of-00006.parquet"]
KSS_ROWS = "https://datasets-server.huggingface.co/rows?dataset=Bingsu/KSS_Dataset&config=default&split=train"
KSS_OFFSETS = [0, 3200, 6400, 9600]
BUILTIN = [  # (XTTS 화자, 성별, 한국어 이름)
    ("Damien Black", "male", "데미안"), ("Craig Gutsy", "male", "크레이그"),
    ("Viktor Menelaos", "male", "빅토르"), ("Andrew Chipper", "male", "앤드류"),
    ("Ana Florence", "female", "애나"), ("Claribel Dervla", "female", "클라리벨"),
    ("Daisy Studious", "female", "데이지"), ("Sofia Hellen", "female", "소피아"),
]
NAMES = {
    "male": "민준 도윤 시우 하준 지호 준서 건우 현우 우진 선우 서준 연우 유준 정우 승현 지훈".split(),
    "female": "서연 하은 지우 서윤 민서 하린 지아 수아 채원 지유 윤서 다은 예린 소율 나은 유나".split(),
    "unknown": "하늘 바다 솔 별 누리 가람 한결 이든".split(),
}
SAMPLE_TEXT = "안녕하세요, 저는 {name}{josa}. 오늘 오후 3시에 커피를 2잔 마셨어요."


def josa(name: str) -> str:
    last = name[-1]
    if "가" <= last <= "힣":
        return "이에요" if (ord(last) - 0xAC00) % 28 else "예요"
    return "이에요"


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print("download", dest.name, flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def zeroth_refs(max_speakers: int) -> dict[int, list[Path]]:
    import pyarrow.parquet as pq

    out_root = CACHE / "zeroth" / "refs"
    clips: dict[int, list[tuple[str, bytes]]] = {}
    for name in ZEROTH_FILES:
        table = pq.read_table(download(ZEROTH + name, CACHE / "zeroth" / name), columns=["speaker_id", "id", "audio"])
        for spk, uid, audio in zip(table.column("speaker_id").to_pylist(), table.column("id").to_pylist(),
                                   table.column("audio").to_pylist()):
            got = clips.setdefault(spk, [])
            if len(got) < 3 and 4.0 <= sf.info(io.BytesIO(audio["bytes"])).duration <= 12.0:
                got.append((uid, audio["bytes"]))
    refs = {}
    for spk in sorted(clips)[:max_speakers]:
        paths = []
        for uid, data in clips[spk]:
            path = out_root / str(spk) / f"{uid}.flac"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            paths.append(path)
        if paths:
            refs[spk] = paths
    return refs


def kss_refs() -> list[Path]:
    paths = []
    for offset in KSS_OFFSETS:
        dest = CACHE / "kss" / f"{offset}.wav"
        if not dest.exists():
            with urllib.request.urlopen(f"{KSS_ROWS}&offset={offset}&length=100") as res:
                rows = json.load(res)["rows"]
            pick = next(r["row"] for r in rows if 5.0 <= r["row"]["duration"] <= 10.0)
            download(pick["audio"][0]["src"], dest)
        paths.append(dest)
    return paths


def median_f0(paths: list[Path]) -> float:
    import librosa

    audio = np.concatenate([librosa.load(p, sr=16000)[0] for p in paths])
    f0, voiced, _ = librosa.pyin(audio, fmin=65, fmax=400, sr=16000)
    f0 = f0[voiced]
    return float(np.median(f0)) if len(f0) else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-zeroth", type=int, default=24)
    args = parser.parse_args()

    (VOICES / "samples").mkdir(parents=True, exist_ok=True)
    registry_path = VOICES / "voices.json"
    registry = {e["key"]: e for e in json.loads(registry_path.read_text(encoding="utf-8"))} \
        if registry_path.exists() else {}
    used = {e["name"] for e in registry.values()}

    def next_name(gender):
        for name in NAMES[gender]:
            if name not in used:
                used.add(name)
                return name
        return f"화자{len(used) + 1}"

    # (key, group, license, 참고 음성 목록 또는 내장 화자 이름, 성별 고정값, 이름 고정값)
    plans = [("kss_f", "KSS", "CC BY-NC-SA 4.0", kss_refs(), "female", "KSS 성우")]
    plans += [(f"zeroth_{spk}", "Zeroth-Korean", "CC BY 4.0", paths, None, None)
              for spk, paths in zeroth_refs(args.max_zeroth).items()]
    plans += [(f"xtts_{g[0]}_{spk.split()[0].lower()}", "XTTS 내장", "Coqui Public Model License", spk, g, ko)
              for spk, g, ko in BUILTIN]

    model = load_xtts(os.environ.get("DEVICE", "cpu"))
    builtin = model.speaker_manager.speakers
    for key, group, license_, ref, gender, name in plans:
        if key in registry and (VOICES / f"{key}.pt").exists():
            continue
        if isinstance(ref, str):
            if ref not in builtin:
                print("내장 화자 없음:", ref)
                continue
            gpt, emb = builtin[ref]["gpt_cond_latent"], builtin[ref]["speaker_embedding"]
            tags = ["XTTS 내장"]
        else:
            gpt, emb = model.get_conditioning_latents(audio_path=[str(p) for p in ref], gpt_cond_len=30,
                                                      gpt_cond_chunk_len=4, max_ref_length=30)
            f0 = median_f0(ref)
            gender = gender or estimate_gender(f0)
            tags = voice_tags(f0, gender)
        name = name or next_name(gender)
        torch.save({"gpt_cond_latent": gpt.cpu(), "speaker_embedding": emb.cpu()}, VOICES / f"{key}.pt")
        text = normalize(SAMPLE_TEXT.format(name=name, josa=josa(name)))
        wav = model.inference(text, "ko", gpt, emb, temperature=0.5)["wav"]
        sf.write(VOICES / "samples" / f"{key}.wav", wav, SAMPLE_RATE)
        registry[key] = {"key": key, "name": name, "gender": gender, "tags": tags, "group": group,
                         "license": license_, "type": "latent", "sample": f"samples/{key}.wav"}
        registry_path.write_text(json.dumps(list(registry.values()), ensure_ascii=False, indent=1), encoding="utf-8")
        print("saved", key, name, gender, tags, flush=True)
    print(f"done: {len(registry)} voices")


if __name__ == "__main__":
    main()
