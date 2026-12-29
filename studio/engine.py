"""생성 엔진. 서버는 synthesize()만 부르므로 나중에 원격 GPU 엔진(C안)으로 바꿀 수 있다."""
import copy
import os
from pathlib import Path

import numpy as np
import torch

from ko_norm import normalize
from studio.textsplit import split_text
from studio.voices import Voice

SAMPLE_RATE = 24000
GAP_SECONDS = 0.25
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"


class EmptyTextError(ValueError):
    """정규화 후 읽을 글자가 없는 대사."""


def load_xtts(device: str = "cpu"):
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    from TTS.api import TTS
    return TTS(MODEL_NAME).to(device).synthesizer.tts_model


def load_finetuned_gpt(base_model, gpt_path: Path):
    """기본 모델을 복사한 뒤 Kaggle에서 학습한 GPT 가중치(fp16)를 덮어쓴다."""
    data = torch.load(gpt_path, map_location="cpu", weights_only=False)
    gpt = {k: v.float() for k, v in data["gpt"].items()}
    model = copy.deepcopy(base_model)
    missing, unexpected = model.load_state_dict(gpt, strict=False)
    if unexpected:
        raise ValueError(f"학습 가중치 키가 맞지 않아요: {unexpected[:3]}")
    model.eval()
    return model


class LocalXttsEngine:
    def __init__(self, voices_root: Path, device: str = "cpu", model=None, model_loader=None):
        self.voices_root = Path(voices_root)
        self.device = device
        self.model = model if model is not None else load_xtts(device)
        self.model_loader = model_loader or (lambda path: load_finetuned_gpt(self.model, path))
        self._latents = {}
        self._finetuned = {}  # 메모리를 아끼려고 학습 모델은 최대 1개만 둔다

    def model_for(self, voice: Voice):
        if voice.type != "finetuned":
            return self.model
        if voice.model not in self._finetuned:
            self._finetuned.clear()
            self._finetuned[voice.model] = self.model_loader(self.voices_root / "finetuned" / voice.model / "gpt.pt")
        return self._finetuned[voice.model]

    def latent(self, voice: Voice):
        if voice.key not in self._latents:
            data = torch.load(self.voices_root / f"{voice.key}.pt", map_location=self.device)
            self._latents[voice.key] = (data["gpt_cond_latent"], data["speaker_embedding"])
        return self._latents[voice.key]

    def synthesize(self, voice: Voice, text: str, speed: float = 1.0, temperature: float = 0.5):
        normalized = normalize(text)
        chunks = split_text(normalized)
        if not chunks:
            raise EmptyTextError("읽을 글자가 없어요")
        model = self.model_for(voice)
        gpt, emb = self.latent(voice)
        gap = np.zeros(int(GAP_SECONDS * SAMPLE_RATE), dtype=np.float32)
        pieces = []
        for i, chunk in enumerate(chunks):
            out = model.inference(chunk, "ko", gpt, emb, temperature=temperature, speed=speed)
            if i:
                pieces.append(gap)
            pieces.append(np.asarray(out["wav"], dtype=np.float32))
        return np.concatenate(pieces), SAMPLE_RATE, " ".join(chunks)
