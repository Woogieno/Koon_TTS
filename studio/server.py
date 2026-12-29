"""Koon Studio 서버. 실행: python -m studio.server  (http://127.0.0.1:7860)"""
import io
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from studio.engine import EmptyTextError
from studio.voices import load_voices

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
MAX_CHARS = 500
EXPORT_GAP = 0.4
ID_RE = re.compile(r"^[0-9a-f]{12}$")
KEY_RE = re.compile(r"^[a-z0-9_]+$")
DEFAULT_LINES = [
    "안녕하세요, 만나서 반가워요.",
    "2026년 12월 29일 오후 3시 45분, 1,250원짜리 커피를 3잔 샀어요.",
    "AI 모델을 GPU에서 fine-tuning 하려면 VRAM이 16GB는 필요해요.",
    "정말요? 진짜 그랬다고요? 아, 그렇구나.",
    "오늘 하루도 수고 많으셨어요. 푹 쉬시고 내일 또 만나요.",
]


class TtsRequest(BaseModel):
    voice: str
    text: str
    speed: float = Field(1.0, ge=0.5, le=2.0)
    temperature: float = Field(0.5, ge=0.05, le=1.0)


class ExportRequest(BaseModel):
    ids: list[str]
    gap: float = Field(EXPORT_GAP, ge=0.0, le=5.0)


class LineRequest(BaseModel):
    text: str


def create_app(voices_root: Path, outputs: Path, lines_path: Path, engine) -> FastAPI:
    voices_root, outputs, lines_path = Path(voices_root), Path(outputs), Path(lines_path)
    outputs.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    app = FastAPI(title="Koon Studio")

    def read_lines():
        if not lines_path.exists():
            return [{"id": uuid.uuid4().hex[:12], "text": t} for t in DEFAULT_LINES]
        return json.loads(lines_path.read_text(encoding="utf-8"))

    def write_lines(lines):
        lines_path.write_text(json.dumps(lines, ensure_ascii=False, indent=1), encoding="utf-8")

    @app.get("/api/voices")
    def voices():
        return [dict(v.to_dict(), sample_url=f"/voices/samples/{v.key}.wav")
                for v in load_voices(voices_root).values()]

    @app.get("/voices/samples/{name}")
    def sample(name: str):
        if not name.endswith(".wav") or not KEY_RE.match(name[:-4]):
            raise HTTPException(400, "잘못된 이름이에요")
        path = voices_root / "samples" / name
        if not path.exists():
            raise HTTPException(404, "샘플이 없어요")
        return FileResponse(path, media_type="audio/wav")

    @app.post("/api/tts")
    def tts(req: TtsRequest):
        voice = load_voices(voices_root).get(req.voice)
        if voice is None:
            raise HTTPException(404, "없는 캐릭터예요")
        text = req.text.strip()
        if not text:
            raise HTTPException(400, "대사를 입력해 주세요")
        if len(text) > MAX_CHARS:
            raise HTTPException(400, f"대사는 {MAX_CHARS}자까지 넣을 수 있어요")
        started = time.time()
        try:
            with lock:
                wav, sr, normalized = engine.synthesize(voice, text, speed=req.speed, temperature=req.temperature)
        except EmptyTextError as exc:
            raise HTTPException(400, str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(501, str(exc)) from exc
        out_id = uuid.uuid4().hex[:12]
        sf.write(outputs / f"{out_id}.wav", wav, sr)
        return {"id": out_id, "normalized": normalized, "url": f"/outputs/{out_id}.wav",
                "seconds": round(time.time() - started, 2), "duration": round(len(wav) / sr, 2)}

    @app.get("/outputs/{name}")
    def output(name: str):
        if not name.endswith(".wav") or not ID_RE.match(name[:-4]):
            raise HTTPException(400, "잘못된 이름이에요")
        path = outputs / name
        if not path.exists():
            raise HTTPException(404, "결과가 없어요")
        return FileResponse(path, media_type="audio/wav")

    @app.post("/api/export")
    def export(req: ExportRequest):
        if not req.ids or any(not ID_RE.match(i) for i in req.ids):
            raise HTTPException(400, "잘못된 결과 id예요")
        missing = [i for i in req.ids if not (outputs / f"{i}.wav").exists()]
        if missing:
            raise HTTPException(404, "결과가 없어요: " + ", ".join(missing))
        pieces, sr = [], None
        for i in req.ids:
            wav, file_sr = sf.read(outputs / f"{i}.wav", dtype="float32")
            sr = sr or file_sr
            if pieces:
                pieces.append(np.zeros(int(req.gap * sr), dtype=np.float32))
            pieces.append(wav)
        buf = io.BytesIO()
        sf.write(buf, np.concatenate(pieces), sr, format="WAV")
        return Response(buf.getvalue(), media_type="audio/wav",
                        headers={"Content-Disposition": 'attachment; filename="koon-studio.wav"'})

    @app.get("/api/lines")
    def lines():
        return read_lines()

    @app.post("/api/lines")
    def add_line(req: LineRequest):
        text = req.text.strip()
        if not text or len(text) > MAX_CHARS:
            raise HTTPException(400, f"대사는 1~{MAX_CHARS}자여야 해요")
        item = {"id": uuid.uuid4().hex[:12], "text": text}
        write_lines(read_lines() + [item])
        return item

    @app.delete("/api/lines/{line_id}")
    def delete_line(line_id: str):
        write_lines([x for x in read_lines() if x["id"] != line_id])
        return {"ok": True}

    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def main():
    import uvicorn
    from studio.engine import LocalXttsEngine

    voices_root = ROOT / "voices"
    engine = LocalXttsEngine(voices_root, device=os.environ.get("DEVICE", "cpu"))
    app = create_app(voices_root, ROOT / "studio" / "outputs", ROOT / "studio" / "lines.json", engine)
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "7860")))


if __name__ == "__main__":
    main()
