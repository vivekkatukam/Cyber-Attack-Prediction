"""Data loading and preprocessing for NSL-KDD."""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = {"train": "KDDTrain+.txt", "test": "KDDTest+.txt"}

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]
CATEGORICAL = ["protocol_type", "service", "flag"]
FEATURES = [c for c in COLUMNS if c not in ("label", "difficulty")]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

# Raw attack name -> category
ATTACK_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "worm": "DoS", "mailbomb": "DoS",
    # Probe
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R", "perl": "U2R",
    "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}
CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def download(force: bool = False) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for name in FILES.values():
        path = DATA_DIR / name
        if force or not path.exists():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(BASE_URL + name.replace("+", "%2B"), path)


def load(split: str) -> pd.DataFrame:
    download()
    df = pd.read_csv(DATA_DIR / FILES[split], names=COLUMNS)
    df["attack_type"] = df["label"].map(ATTACK_MAP)
    if df["attack_type"].isna().any():
        unknown = df.loc[df["attack_type"].isna(), "label"].unique()
        raise ValueError(f"Unmapped attack labels: {unknown}")
    return df.drop(columns=["difficulty"])


def split_xy(df: pd.DataFrame):
    return df[FEATURES].copy(), df["attack_type"].copy()
