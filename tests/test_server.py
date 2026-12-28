"""studio.server API 테스트 (가짜 엔진 사용)."""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from studio.engine import EmptyTextError  # noqa: E402
from studio.server import create_app  # noqa: E402

ENTRY = {"key": "zeroth_104", "name": "민준", "gender": "male", "tags": ["낮은 목소리"],
         "group": "Zeroth-Korean", "license": "CC BY 4.0", "type": "latent", "sample": "samples/zeroth_104.wav"}


class FakeEngine:
    def synthesize(self, voice, text, speed=1.0, temperature=0.5):
        if text.strip("!") == "":
            raise EmptyTextError("읽을 글자가 없어요")
        return np.full(24000, 0.1, dtype=np.float32), 24000, "정규화: " + text


class TestServer(unittest.TestCase):
    def setUp(self):
        base = Path(tempfile.mkdtemp())
        self.voices = base / "voices"
        (self.voices / "samples").mkdir(parents=True)
        self.outputs = base / "outputs"
        self.lines = base / "lines.json"
        self.client = TestClient(create_app(self.voices, self.outputs, self.lines, FakeEngine()))

    def add_voice(self):
        (self.voices / "voices.json").write_text(json.dumps([ENTRY], ensure_ascii=False), encoding="utf-8")
        sf.write(self.voices / "samples" / "zeroth_104.wav", np.zeros(100, dtype=np.float32), 24000)

    def tts(self, text="안녕", voice="zeroth_104"):
        return self.client.post("/api/tts", json={"voice": voice, "text": text})

    def test_voices_empty_without_registry(self):
        self.assertEqual(self.client.get("/api/voices").json(), [])

    def test_voices_listed_with_sample_url(self):
        self.add_voice()
        voice = self.client.get("/api/voices").json()[0]
        self.assertEqual((voice["key"], voice["name"], voice["gender"]), ("zeroth_104", "민준", "male"))
        self.assertEqual(voice["sample_url"], "/voices/samples/zeroth_104.wav")
        self.assertEqual(self.client.get(voice["sample_url"]).status_code, 200)

    def test_tts_creates_output(self):
        self.add_voice()
        res = self.tts()
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["normalized"], "정규화: 안녕")
        self.assertAlmostEqual(body["duration"], 1.0)
        self.assertTrue((self.outputs / f"{body['id']}.wav").exists())
        self.assertEqual(self.client.get(body["url"]).status_code, 200)

    def test_tts_validation(self):
        self.add_voice()
        self.assertEqual(self.tts(voice="nobody").status_code, 404)
        self.assertEqual(self.tts(text="   ").status_code, 400)
        self.assertEqual(self.tts(text="가" * 501).status_code, 400)
        res = self.tts(text="!!!")
        self.assertEqual((res.status_code, res.json()["detail"]), (400, "읽을 글자가 없어요"))

    def test_export_joins_with_gap(self):
        self.add_voice()
        ids = [self.tts().json()["id"], self.tts().json()["id"]]
        res = self.client.post("/api/export", json={"ids": ids})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["content-type"], "audio/wav")
        wav, sr = sf.read(io.BytesIO(res.content))
        self.assertEqual(len(wav), 24000 * 2 + int(0.4 * 24000))

    def test_export_missing_and_bad_ids(self):
        self.add_voice()
        good = self.tts().json()["id"]
        res = self.client.post("/api/export", json={"ids": [good, "0123456789ab"]})
        self.assertEqual(res.status_code, 404)
        self.assertIn("0123456789ab", res.json()["detail"])
        self.assertEqual(self.client.post("/api/export", json={"ids": ["../x"]}).status_code, 400)

    def test_sample_path_traversal_blocked(self):
        self.add_voice()
        res = self.client.get("/voices/samples/..%2Fvoices.json")
        self.assertIn(res.status_code, (400, 404))
        self.assertNotIn("zeroth_104", res.text)

    def test_lines_crud(self):
        created = self.client.post("/api/lines", json={"text": "안녕하세요"}).json()
        self.assertEqual(created["text"], "안녕하세요")
        self.assertIn(created, self.client.get("/api/lines").json())
        self.assertEqual(self.client.delete(f"/api/lines/{created['id']}").status_code, 200)
        self.assertNotIn(created, self.client.get("/api/lines").json())


if __name__ == "__main__":
    unittest.main()
