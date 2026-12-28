"""studio.engine 단위 테스트 (가짜 XTTS 모델 사용)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from studio.engine import EmptyTextError, LocalXttsEngine  # noqa: E402
from studio.voices import Voice  # noqa: E402


class FakeModel:
    def __init__(self):
        self.texts = []
        self.kwargs = []

    def inference(self, text, language, gpt_cond_latent, speaker_embedding, **kwargs):
        self.texts.append(text)
        self.kwargs.append(kwargs)
        return {"wav": np.full(2400, 0.1, dtype=np.float32)}


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        torch.save({"gpt_cond_latent": torch.zeros(1, 2), "speaker_embedding": torch.zeros(1, 2)},
                   self.root / "v1.pt")
        self.voice = Voice(key="v1", name="민준", gender="male")
        self.model = FakeModel()
        self.engine = LocalXttsEngine(self.root, model=self.model)

    def test_chunks_are_normalized_and_joined_with_silence(self):
        wav, sr, normalized = self.engine.synthesize(self.voice, "커피 3잔. 좋아요!", speed=1.2, temperature=0.3)
        self.assertEqual(self.model.texts, ["커피 세 잔.", "좋아요!"])
        self.assertEqual(sr, 24000)
        self.assertEqual(len(wav), 2400 * 2 + int(0.25 * 24000))
        self.assertEqual(normalized, "커피 세 잔. 좋아요!")
        self.assertEqual(self.model.kwargs[0]["temperature"], 0.3)
        self.assertEqual(self.model.kwargs[0]["speed"], 1.2)

    def test_symbols_only_raises(self):
        with self.assertRaises(EmptyTextError):
            self.engine.synthesize(self.voice, "!!!")
        self.assertEqual(self.model.texts, [])

    def test_finetuned_voice_uses_loaded_model_once(self):
        torch.save({"gpt_cond_latent": torch.zeros(1, 2), "speaker_embedding": torch.zeros(1, 2)},
                   self.root / "ft_v1.pt")
        ft_model, calls = FakeModel(), []

        def loader(path):
            calls.append(path)
            return ft_model

        engine = LocalXttsEngine(self.root, model=self.model, model_loader=loader)
        voice = Voice(key="ft_v1", name="민준", gender="male", type="finetuned", model="ko_v1")
        engine.synthesize(voice, "안녕")
        engine.synthesize(voice, "반가워")
        self.assertEqual(ft_model.texts, ["안녕", "반가워"])
        self.assertEqual(self.model.texts, [])
        self.assertEqual(calls, [self.root / "finetuned" / "ko_v1" / "gpt.pt"])

if __name__ == "__main__":
    unittest.main()
