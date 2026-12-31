"""Fixed ETTh2 protocol. Row numbers are zero-based and exclude the header."""
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data" / "ETTh2.csv"
SHA = "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b"
COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
TRAIN, VALID, TEST = 8640, 11520, 14400
LOOKBACK, HORIZON, SHOW = 336, 96, 104
CONFIGS = {
    "FusAD": dict(seq_len=LOOKBACK, pred_len=HORIZON, patch_size=32,
                  emb_dim=64, depth=3, dropout=0.5, mask_ratio=0.4,
                  ASM=True, IFM=True, adaptive_filter=True),
    "PatchTST": dict(seq_len=LOOKBACK, pred_len=HORIZON, enc_in=7,
                     e_layers=3, n_heads=4, d_model=16, d_ff=128, dropout=0.3,
                     fc_dropout=0.3, head_dropout=0., individual=0, patch_len=16,
                     stride=8, padding_patch="end", revin=1, affine=0,
                     subtract_last=0, decomposition=0, kernel_size=25)
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data():
    if sha256(CSV) != SHA:
        raise ValueError("Expected the packaged ETTh2.csv (see SHA-256 in common.py)")
    with CSV.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader) != ["date"] + COLUMNS:
            raise ValueError("Wrong channel order")
        rows = list(reader)
    dates = np.array([r[0] for r in rows])
    raw = np.array([r[1:] for r in rows], dtype=np.float64)
    if raw.shape != (17420, 7) or not np.isfinite(raw).all():
        raise ValueError("Invalid ETTh2.csv")
    if not (np.diff(dates.astype("datetime64[h]")) == np.timedelta64(1, "h")).all():
        raise ValueError("Non-hourly timestamp sequence")
    mean, scale = raw[:TRAIN].mean(0), raw[:TRAIN].std(0, ddof=0)
    z = ((raw - mean) / scale).astype(np.float32)
    return dates, raw, z, mean, scale


def windows(z, start, end):
    """Predict rows in [start,end), with a stride of one hour."""
    t = z[start-LOOKBACK:end].unfold(0, LOOKBACK + HORIZON, 1).permute(0, 2, 1)
    return t[:, :LOOKBACK, :].contiguous(), t[:, LOOKBACK:, :].contiguous()


def build(name, cfg):
    if name == "FusAD":
        from models.fusad.network import FusAD as Network
    elif name == "PatchTST":
        from models.patchtst.PatchTST import Model as Network
    else:
        raise ValueError(name)
    return Network(SimpleNamespace(**cfg)).float()


def load(name, folder, device="cpu"):
    checkpoint = torch.load(Path(folder) / f"{name}.pt", map_location="cpu", weights_only=True)
    if (checkpoint["model"] != name or checkpoint["config"] != CONFIGS[name]
            or checkpoint["data_sha256"] != SHA or checkpoint["phase"] != "forecast"):
        raise ValueError(f"Incompatible {name} checkpoint")
    model = build(name, checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().to(device), checkpoint
