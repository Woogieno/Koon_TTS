"""캐릭터(목소리) 목록 읽기와 성별·태그 추정."""
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

TYPES = {"latent", "finetuned"}


@dataclass
class Voice:
    key: str
    name: str
    gender: str
    tags: list[str] = field(default_factory=list)
    group: str = ""
    license: str = ""
    type: str = "latent"
    sample: str = ""
    model: str = ""  # type == "finetuned"일 때 voices/finetuned/<model>/gpt.pt

    def to_dict(self) -> dict:
        return asdict(self)


def _read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_voices(root: Path) -> dict[str, Voice]:
    root = Path(root)
    overrides = _read_json(root / "overrides.json", {})
    voices = {}
    for entry in _read_json(root / "voices.json", []):
        if entry.get("type") not in TYPES:
            continue
        entry = {**entry, **overrides.get(entry["key"], {})}
        known = {k: entry[k] for k in Voice.__dataclass_fields__ if k in entry}
        voices[entry["key"]] = Voice(**known)
    return voices


def estimate_gender(f0_median_hz: float) -> str:
    if not f0_median_hz or math.isnan(f0_median_hz):
        return "unknown"
    return "male" if f0_median_hz < 165 else "female"


def voice_tags(f0_median_hz: float, gender: str) -> list[str]:
    if gender == "male":
        low, high, middle = 120, 145, "차분한 목소리"
    elif gender == "female":
        low, high, middle = 200, 240, "또렷한 목소리"
    else:
        return []
    if f0_median_hz < low:
        return ["낮은 목소리" if gender == "male" else "차분한 목소리"]
    if f0_median_hz > high:
        return ["밝은 목소리"]
    return [middle]
