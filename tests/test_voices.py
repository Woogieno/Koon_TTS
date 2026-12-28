"""studio.voices 단위 테스트."""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from studio.voices import estimate_gender, load_voices, voice_tags  # noqa: E402

ENTRY = {"key": "zeroth_104", "name": "민준", "gender": "male", "tags": ["낮은 목소리"],
         "group": "Zeroth-Korean", "license": "CC BY 4.0", "type": "latent", "sample": "samples/zeroth_104.wav"}


class TestLoadVoices(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def write(self, name, data):
        (self.root / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def test_missing_file_gives_empty(self):
        self.assertEqual(load_voices(self.root), {})

    def test_unknown_type_is_skipped(self):
        self.write("voices.json", [ENTRY, dict(ENTRY, key="x", type="foo")])
        self.assertEqual(list(load_voices(self.root)), ["zeroth_104"])

    def test_overrides_apply(self):
        self.write("voices.json", [ENTRY])
        self.write("overrides.json", {"zeroth_104": {"name": "철수", "tags": ["친근한"]}})
        voice = load_voices(self.root)["zeroth_104"]
        self.assertEqual((voice.name, voice.tags, voice.gender), ("철수", ["친근한"], "male"))

    def test_finetuned_model_field(self):
        self.write("voices.json", [dict(ENTRY, key="ft_zeroth_104", type="finetuned", model="ko_v1")])
        self.assertEqual(load_voices(self.root)["ft_zeroth_104"].model, "ko_v1")


class TestGender(unittest.TestCase):
    def test_estimate_gender(self):
        self.assertEqual(estimate_gender(110), "male")
        self.assertEqual(estimate_gender(220), "female")
        self.assertEqual(estimate_gender(0), "unknown")
        self.assertEqual(estimate_gender(math.nan), "unknown")

    def test_voice_tags(self):
        self.assertEqual(voice_tags(110, "male"), ["낮은 목소리"])
        self.assertEqual(voice_tags(250, "female"), ["밝은 목소리"])
        self.assertEqual(voice_tags(220, "female"), ["또렷한 목소리"])


if __name__ == "__main__":
    unittest.main()
