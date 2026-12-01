"""Load a locally trained bundle; manifest hashes detect accidental mixing."""
import hashlib
import json
from pathlib import Path

from .contract import FEATURES, validate_artifacts


def load_bundle(directory):
    import joblib
    from tensorflow.keras.models import load_model

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if tuple(manifest["features"]) != FEATURES:
        raise ValueError("Artifact feature manifest is incompatible")
    for name in ("model.keras", "scaler.joblib", "labels.joblib"):
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if manifest["sha256"].get(name) != actual:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    # Only load artifacts trained locally or received from a trusted source.
    model = load_model(directory / "model.keras", compile=False, safe_mode=True)
    scaler = joblib.load(directory / "scaler.joblib")
    encoder = joblib.load(directory / "labels.joblib")
    if list(validate_artifacts(model, scaler, encoder)) != manifest["labels"]:
        raise ValueError("Artifact labels do not match manifest")
    return model, scaler, encoder
