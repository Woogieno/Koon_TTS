"""Kaggle에서 학습한 GPT(gpt_ko.pt)를 등록하고, 같은 화자들을 '학습된 목소리' 캐릭터로 추가한다.

실행: python -m studio.import_finetuned --gpt ~/Downloads/gpt_ko.pt [--model-id ko_v1] [--limit N]
결과: voices/finetuned/<model-id>/gpt.pt, voices/ft_<key>.pt, voices/samples/ft_<key>.wav, voices.json 항목
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import soundfile as sf
import torch

from ko_norm import normalize
from studio.build_voices import CACHE, SAMPLE_TEXT, VOICES, josa
from studio.engine import SAMPLE_RATE, load_finetuned_gpt, load_xtts

GROUP = "학습된 목소리"


def refs_for(entry: dict) -> list[Path]:
    if entry["key"] == "kss_f":
        return sorted((CACHE / "kss").glob("*.wav"))
    if entry["key"].startswith("zeroth_"):
        return sorted((CACHE / "zeroth" / "refs" / entry["key"].split("_", 1)[1]).glob("*.flac"))
    return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpt", required=True, type=Path)
    parser.add_argument("--model-id", default="ko_v1")
    parser.add_argument("--limit", type=int, default=0, help="앞에서부터 N명만 등록 (확인용)")
    args = parser.parse_args()

    target = VOICES / "finetuned" / args.model_id / "gpt.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.gpt.resolve() != target.resolve():
        shutil.copyfile(args.gpt, target)
    meta = torch.load(target, map_location="cpu", weights_only=False)
    info = {k: meta[k] for k in ("speakers", "samples", "epochs") if k in meta}
    (target.parent / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("학습 정보:", {k: (len(v) if isinstance(v, list) else v) for k, v in info.items()}, flush=True)

    registry_path = VOICES / "voices.json"
    registry = {e["key"]: e for e in json.loads(registry_path.read_text(encoding="utf-8"))}
    sources = [e for e in registry.values() if e["type"] == "latent" and refs_for(e)]
    if args.limit:
        sources = sources[:args.limit]

    model = load_finetuned_gpt(load_xtts(os.environ.get("DEVICE", "cpu")), target)
    for src in sources:
        key = f"ft_{src['key']}"
        gpt, emb = model.get_conditioning_latents(audio_path=[str(p) for p in refs_for(src)], gpt_cond_len=30,
                                                  gpt_cond_chunk_len=4, max_ref_length=30)
        torch.save({"gpt_cond_latent": gpt.cpu(), "speaker_embedding": emb.cpu()}, VOICES / f"{key}.pt")
        text = normalize(SAMPLE_TEXT.format(name=src["name"], josa=josa(src["name"])))
        sf.write(VOICES / "samples" / f"{key}.wav", model.inference(text, "ko", gpt, emb, temperature=0.5)["wav"],
                 SAMPLE_RATE)
        registry[key] = {**src, "key": key, "tags": src["tags"] + ["학습됨"], "group": GROUP, "type": "finetuned",
                         "model": args.model_id, "sample": f"samples/{key}.wav"}
        registry_path.write_text(json.dumps(list(registry.values()), ensure_ascii=False, indent=1), encoding="utf-8")
        print("saved", key, src["name"], flush=True)
    print(f"done: {len(sources)} finetuned voices ({args.model_id})")


if __name__ == "__main__":
    main()
