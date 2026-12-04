"""Expert-reviewed face requirements, separate from inferred calibration regions."""

import json
from pathlib import Path

from .paths import PROJECT_ROOT


DEFAULT_PATH = PROJECT_ROOT / "artifacts" / "sign_requirements.json"
STATES = {"unconfirmed", "required", "not_required"}


def face_requirement(label: str, path: str | Path = DEFAULT_PATH) -> str:
    path = Path(path)
    if not path.is_file():
        return "unconfirmed"
    with path.open(encoding="utf-8") as source:
        metadata = json.load(source)
    if metadata.get("schema_version") != 1 or not isinstance(metadata.get("labels"), dict):
        raise ValueError("Invalid sign requirements metadata")
    entry = metadata["labels"].get(label, {"face": "unconfirmed"})
    if not isinstance(entry, dict) or entry.get("face") not in STATES:
        raise ValueError(f"Invalid face requirement for {label}")
    return entry["face"]
