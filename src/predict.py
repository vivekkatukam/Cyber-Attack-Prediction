"""Inference helpers shared by the dashboard and CLI."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from .data import FEATURES

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "nids_model.joblib"

SEVERITY = {"Normal": "None", "Probe": "Medium", "R2L": "High", "DoS": "High", "U2R": "Critical"}
DESCRIPTION = {
    "Normal": "Legitimate traffic.",
    "DoS": "Denial of Service: flooding a host/service to exhaust resources (e.g. neptune, smurf).",
    "Probe": "Reconnaissance: scanning hosts/ports for weaknesses (e.g. nmap, portsweep).",
    "R2L": "Remote-to-Local: unauthorised remote access attempt (e.g. guess_passwd, warezclient).",
    "U2R": "User-to-Root: privilege escalation from a normal account (e.g. buffer_overflow, rootkit).",
}


def load_bundle(path: Path = MODEL_PATH) -> dict:
    return joblib.load(path)


def predict(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Return a frame with prediction, confidence, is_attack and per-class probabilities."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} required column(s): {missing[:6]}...")
    X = bundle["preprocessor"].transform(df[FEATURES])
    proba = bundle["model"].predict_proba(X)
    classes = bundle["label_encoder"].classes_
    idx = proba.argmax(axis=1)
    out = pd.DataFrame(proba, columns=[f"p_{c}" for c in classes], index=df.index)
    out.insert(0, "prediction", classes[idx])
    out.insert(1, "confidence", proba.max(axis=1))
    out.insert(2, "is_attack", out["prediction"] != "Normal")
    out.insert(3, "severity", out["prediction"].map(SEVERITY))
    return out


if __name__ == "__main__":
    import sys
    from .data import COLUMNS
    b = load_bundle()
    d = pd.read_csv(sys.argv[1])
    r = predict(d, b)
    print(r["prediction"].value_counts())
