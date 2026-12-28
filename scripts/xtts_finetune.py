"""XTTS-v2 한국어 파인튜닝: KSS + Zeroth-Korean 여러 화자로 GPT를 학습하고, 학습된 GPT 가중치만 내보낸다.

Kaggle (GPU T4, KSS를 Input으로 붙인 상태):
    python xtts_finetune.py --out /kaggle/working/ft --epochs 2
로컬 동작 확인 (CPU, 몇 스텝):
    python xtts_finetune.py --out /tmp/ft --kss-max 6 --zeroth-max 6 --epochs 1 --batch 2 --smoke

결과: <out>/gpt_ko.pt  (xtts.gpt.* 가중치, fp16) — studio/import_finetuned.py로 Mac에 등록한다.
"""
import argparse
import glob
import io
import os
import random
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # Kaggle T4 x2: trainer는 GPU가 여러 장이면 지정을 요구한다
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), "/kaggle/working"]

import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from ko_norm import normalize  # noqa: E402

HF_BASE = "https://huggingface.co/coqui/XTTS-v2/resolve/main/"
BASE_FILES = ["model.pth", "config.json", "vocab.json", "dvae.pth", "mel_stats.pth"]
ZEROTH = "https://huggingface.co/datasets/kresnik/zeroth_korean/resolve/main/data/"
MIN_SEC, MAX_SEC = 2.0, 11.0


def fetch(url, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print("download", dest.name, flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def kss_items(limit: int, kss_dir: str | None):
    pattern = os.path.join(kss_dir or "/kaggle/input", "**", "transcript.v.1.*.txt")
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        print("KSS 없음:", pattern)
        return []
    root = os.path.dirname(hits[0])
    wav_index = {os.path.relpath(p, root).split(os.sep, 1)[-1]: p
                 for p in glob.glob(os.path.join(root, "**", "*.wav"), recursive=True)}
    items = []
    for line in open(hits[0], encoding="utf-8"):
        f = line.rstrip("\n").split("|")
        if len(f) < 5:
            continue
        try:
            dur = float(f[4])
        except ValueError:
            continue
        path = wav_index.get(f[0]) or wav_index.get(os.path.join("kss", f[0]))
        if path and MIN_SEC <= dur <= MAX_SEC:
            items.append((path, f[2], "kss"))
    random.Random(0).shuffle(items)
    return items[:limit]


def zeroth_items(limit: int, shards: int, work: Path):
    import pyarrow.parquet as pq

    names = ["test-00000-of-00001.parquet"] + [f"train-0000{i}-of-00006.parquet" for i in range(shards)]
    wav_dir = work / "zeroth_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for name in names:
        table = pq.read_table(fetch(ZEROTH + name, work / "zeroth" / name), columns=["speaker_id", "id", "audio", "text"])
        for spk, uid, audio, text in zip(*(table.column(c).to_pylist() for c in ["speaker_id", "id", "audio", "text"])):
            data = audio["bytes"]
            if not MIN_SEC <= sf.info(io.BytesIO(data)).duration <= MAX_SEC:
                continue
            path = wav_dir / f"{uid}.flac"
            if not path.exists():
                path.write_bytes(data)
            items.append((str(path), text, f"zeroth_{spk}"))
    random.Random(1).shuffle(items)
    return items[:limit]


def make_formatter(items):
    def formatter(root_path, meta_file, **kwargs):  # noqa: ARG001
        # coqui는 audio_file이 root_path 아래에 있어야 해서, 여러 위치의 절대 경로를 쓰려고 "/"를 루트로 둔다.
        return [{"text": normalize(text), "audio_file": os.path.abspath(path), "speaker_name": spk, "root_path": "/"}
                for path, text, spk in items]
    return formatter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--kss-dir", default=None)
    p.add_argument("--kss-max", type=int, default=4000)
    p.add_argument("--zeroth-max", type=int, default=4000)
    p.add_argument("--zeroth-shards", type=int, default=1)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--smoke", action="store_true", help="CPU에서 몇 스텝만 돌려 파이프라인 확인")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("FT_WORK", "/tmp/koon_ft"))
    run_dir = work / "run"  # 체크포인트(수 GB)는 출력 폴더 밖에 둔다
    base = work / "xtts_base"
    for name in BASE_FILES:
        fetch(HF_BASE + name, base / name)

    items = kss_items(args.kss_max, args.kss_dir) + zeroth_items(args.zeroth_max, args.zeroth_shards, work)
    speakers = sorted({s for _, _, s in items})
    print(f"samples {len(items)}, speakers {len(speakers)}", flush=True)
    if len(items) < 4:
        sys.exit("학습 데이터가 부족해요")

    from trainer import Trainer, TrainerArgs
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.datasets import load_tts_samples
    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig
    from TTS.tts.models.xtts import XttsAudioConfig

    dataset = BaseDatasetConfig(formatter="koon", dataset_name="koon_ko", path=str(work), meta_file_train="unused",
                                language="ko")
    model_args = GPTArgs(
        max_conditioning_length=132300, min_conditioning_length=66150, debug_loading_failures=False,
        max_wav_length=255995, max_text_length=200,
        mel_norm_file=str(base / "mel_stats.pth"), dvae_checkpoint=str(base / "dvae.pth"),
        xtts_checkpoint=str(base / "model.pth"), tokenizer_file=str(base / "vocab.json"),
        gpt_num_audio_tokens=1026, gpt_start_audio_token=1024, gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True, gpt_use_perceiver_resampler=True,
    )
    config = GPTTrainerConfig(
        epochs=args.epochs, output_path=str(run_dir), model_args=model_args, run_name="koon_ko", project_name="koon",
        dashboard_logger="tensorboard", audio=XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050,
                                                              output_sample_rate=24000),
        batch_size=args.batch, batch_group_size=48, eval_batch_size=args.batch,
        num_loader_workers=0 if args.smoke else 4, eval_split_max_size=64, print_step=25, plot_step=100,
        log_model_step=1000, save_step=1_000_000, save_n_checkpoints=1, save_checkpoints=True, print_eval=False,
        optimizer="AdamW", optimizer_wd_only_on_weights=True,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2}, lr=args.lr,
        lr_scheduler="MultiStepLR", lr_scheduler_params={"milestones": [900000, 2700000, 5400000], "gamma": 0.5,
                                                         "last_epoch": -1},
        test_sentences=[], datasets=[dataset],
    )
    model = GPTTrainer.init_from_config(config)
    train_samples, eval_samples = load_tts_samples(config, eval_split=True, formatter=make_formatter(items),
                                                   eval_split_max_size=config.eval_split_max_size,
                                                   eval_split_size=2 if args.smoke else 0.01)
    trainer = Trainer(TrainerArgs(restore_path=None, skip_train_epoch=False, start_with_eval=False,
                                  grad_accum_steps=args.accum),
                      config, output_path=str(run_dir), model=model, train_samples=train_samples,
                      eval_samples=eval_samples)
    trainer.fit()

    ckpts = sorted(glob.glob(str(run_dir / "**" / "*.pth"), recursive=True), key=os.path.getmtime)
    ckpts = [c for c in ckpts if os.path.basename(c).startswith(("best_model", "checkpoint"))]
    if not ckpts:
        sys.exit("체크포인트를 찾지 못했어요")
    best = next((c for c in reversed(ckpts) if "best_model" in os.path.basename(c)), ckpts[-1])
    state = torch.load(best, map_location="cpu", weights_only=False)["model"]
    gpt = {k[len("xtts."):]: v.half() for k, v in state.items() if k.startswith("xtts.gpt.")}
    torch.save({"gpt": gpt, "speakers": speakers, "samples": len(items), "epochs": args.epochs, "source": best},
               out / "gpt_ko.pt")
    size = (out / "gpt_ko.pt").stat().st_size / 1e6
    print(f"exported {out / 'gpt_ko.pt'} ({len(gpt)} tensors, {size:.0f} MB) from {best}", flush=True)


if __name__ == "__main__":
    main()
