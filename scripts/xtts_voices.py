"""XTTS-v2로 여러 공개 음성 데이터셋의 화자를 한꺼번에 복제해 비교한다.

사용법 (Kaggle, XTTS 가상환경의 python으로 실행):
    python xtts_voices.py "읽을 문장" [out_dir]

화자 출처
- KSS (CC BY-NC-SA 4.0): 노트북 Input에 KSS 데이터셋을 붙여 두면 여성 성우 1명
- Zeroth-Korean (CC BY 4.0): Hugging Face kresnik/zeroth_korean에서 테스트 세트 + 학습 세트 1개 조각
- XTTS-v2 내장 화자 (Coqui Public Model License)

환경 변수: TEMP(기본 0.5), MAX_ZEROTH(기본 24), ZEROTH_TRAIN_SHARDS(기본 1)
"""
import csv
import glob
import io
import os
import sys
import urllib.request

os.environ.setdefault("COQUI_TOS_AGREED", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), "/kaggle/working"]

import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
from ko_norm import normalize  # noqa: E402

TEXT = sys.argv[1] if len(sys.argv) > 1 else "안녕하세요, 오늘 오후 3시에 커피를 2잔 마셨어요. 날씨가 좋아서 공원도 한 바퀴 걸었답니다."
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working/out/voices"
REFS = os.path.join(os.path.dirname(OUT), "refs")
TEMP = float(os.environ.get("TEMP", "0.5"))
MAX_ZEROTH = int(os.environ.get("MAX_ZEROTH", "24"))
TRAIN_SHARDS = int(os.environ.get("ZEROTH_TRAIN_SHARDS", "1"))
ZEROTH = "https://huggingface.co/datasets/kresnik/zeroth_korean/resolve/main/data/"
BUILTIN = {
    "male": ["Damien Black", "Craig Gutsy", "Viktor Menelaos", "Andrew Chipper"],
    "female": ["Ana Florence", "Claribel Dervla", "Daisy Studious"],
}


def kss_voice():
    hits = glob.glob("/kaggle/input/**/transcript.v.1.*.txt", recursive=True)
    if not hits:
        print("KSS 없음: 노트북 Input에 KSS 데이터셋을 붙이면 포함됩니다")
        return []
    root = os.path.dirname(hits[0])
    picks, chapters = [], set()
    for line in open(hits[0], encoding="utf-8"):
        f = line.rstrip("\n").split("|")
        try:
            dur = float(f[4])
        except (IndexError, ValueError):
            continue
        chapter = f[0].split("/")[0]
        if 5.0 <= dur <= 10.0 and chapter not in chapters:
            found = glob.glob(os.path.join(root, "**", f[0]), recursive=True)
            if found:
                picks.append(found[0])
                chapters.add(chapter)
        if len(picks) == 4:
            break
    return [("kss_f", "KSS (여성 성우)", "CC BY-NC-SA 4.0", picks)]


def zeroth_voices():
    os.makedirs("/tmp/zeroth", exist_ok=True)
    files = ["test-00000-of-00001.parquet"] + [f"train-0000{i}-of-00006.parquet" for i in range(TRAIN_SHARDS)]
    clips = {}
    for name in files:
        local = f"/tmp/zeroth/{name}"
        if not os.path.exists(local):
            print("download", name, flush=True)
            urllib.request.urlretrieve(ZEROTH + name, local)
        table = pq.read_table(local, columns=["speaker_id", "id", "audio"])
        for spk, uid, audio in zip(table.column("speaker_id").to_pylist(), table.column("id").to_pylist(),
                                   table.column("audio").to_pylist()):
            got = clips.setdefault(spk, [])
            if len(got) >= 3:
                continue
            data = audio["bytes"]
            if 4.0 <= sf.info(io.BytesIO(data)).duration <= 12.0:
                got.append((uid, data))
    voices = []
    for spk in sorted(clips)[:MAX_ZEROTH]:
        folder = os.path.join(REFS, f"zeroth_{spk}")
        os.makedirs(folder, exist_ok=True)
        paths = []
        for uid, data in clips[spk]:
            path = os.path.join(folder, f"{uid}.flac")
            with open(path, "wb") as fh:
                fh.write(data)
            paths.append(path)
        if paths:
            voices.append((f"zeroth_{spk}", f"Zeroth-Korean 화자 {spk}", "CC BY 4.0", paths))
    return voices


def main():
    os.makedirs(OUT, exist_ok=True)
    text = normalize(TEXT)
    print("text:", text, flush=True)
    voices = kss_voice() + zeroth_voices()

    from TTS.api import TTS
    model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda").synthesizer.tts_model
    builtin = model.speaker_manager.speakers
    for gender, names in BUILTIN.items():
        for name in names:
            if name in builtin:
                voices.append((f"xtts_{gender[0]}_{name.split()[0].lower()}", f"XTTS 내장 {name} ({gender})",
                               "Coqui Public Model License", name))
            else:
                print("내장 화자 없음:", name)

    rows = []
    for key, label, license_, ref in voices:
        if isinstance(ref, str):
            gpt, emb = builtin[ref]["gpt_cond_latent"], builtin[ref]["speaker_embedding"]
            n_refs = 0
        else:
            gpt, emb = model.get_conditioning_latents(audio_path=ref, gpt_cond_len=30, gpt_cond_chunk_len=4,
                                                      max_ref_length=30)
            n_refs = len(ref)
        wav = model.inference(text, "ko", gpt, emb, temperature=TEMP)["wav"]
        path = os.path.join(OUT, f"{key}.wav")
        sf.write(path, wav, 24000)
        rows.append({"file": f"{key}.wav", "voice": label, "license": license_, "ref_clips": n_refs})
        print("saved", path, flush=True)

    with open(os.path.join(OUT, "index.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "voice", "license", "ref_clips"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"done: {len(rows)} voices, temperature={TEMP}")


if __name__ == "__main__":
    main()
