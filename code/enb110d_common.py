from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_recall_curve,
    average_precision_score, roc_auc_score
)


def load_config(path: str | Path = "config.json") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    cfg = json.loads(p.read_text(encoding="utf-8"))
    env_root = os.environ.get("ENB_ROOT")
    if env_root:
        cfg["project_root"] = env_root
    root = Path(cfg["project_root"])
    cfg["project_root_path"] = root
    cfg["data_path"] = root / cfg["data_dir"]
    cfg["output_path"] = root / cfg["output_dir"]
    cfg["output_path"].mkdir(parents=True, exist_ok=True)
    return cfg


def sha256(path: Path, chunk: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class DatasetBundle:
    X: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame
    features: List[str]
    data_dir: Path


def _read_feature_names(path: Path) -> List[str]:
    df = pd.read_csv(path)
    if len(df.columns) == 1:
        return df.iloc[:, 0].astype(str).tolist()
    for c in ["feature_name", "feature", "name", "canonical_feature"]:
        if c in df.columns:
            return df[c].astype(str).tolist()
    return df.iloc[:, 0].astype(str).tolist()


def load_dataset(cfg: dict, mmap: bool = True, verify_sha: bool = True) -> DatasetBundle:
    d = cfg["data_path"]
    paths = {
        "X": d / "X_windows_raw_balanced.npy",
        "y": d / "y_labels_balanced.npy",
        "meta": d / "window_metadata_balanced.csv",
        "features": d / "feature_names_balanced.csv",
        "split": d / "window_metadata_with_strict_splits.csv",
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required frozen 110D files:\n" + "\n".join(missing))

    if verify_sha:
        x_sha = sha256(paths["X"])
        y_sha = sha256(paths["y"])
        if x_sha != cfg["expected_x_sha256"]:
            raise RuntimeError(f"X SHA mismatch: {x_sha}")
        if y_sha != cfg["expected_y_sha256"]:
            raise RuntimeError(f"y SHA mismatch: {y_sha}")

    X = np.load(paths["X"], mmap_mode="r" if mmap else None, allow_pickle=False)
    y = np.load(paths["y"], mmap_mode="r" if mmap else None, allow_pickle=False)
    meta = pd.read_csv(paths["meta"])
    split = pd.read_csv(paths["split"])
    features = _read_feature_names(paths["features"])

    exp_shape = tuple(cfg["expected_shape"])
    if tuple(X.shape) != exp_shape:
        raise RuntimeError(f"Unexpected X shape {X.shape}, expected {exp_shape}")
    if tuple(y.shape) != (exp_shape[0],):
        raise RuntimeError(f"Unexpected y shape {y.shape}")
    if len(meta) != exp_shape[0] or len(split) != exp_shape[0]:
        raise RuntimeError("Metadata row count does not match X")
    if len(features) != exp_shape[2]:
        raise RuntimeError(f"Expected {exp_shape[2]} features, found {len(features)}")

    # Preserve the frozen row order. Join split-only columns by row position.
    for c in split.columns:
        if c not in meta.columns:
            meta[c] = split[c].values
        elif c in ["strict_split", "group_id"]:
            a = meta[c].astype(str).to_numpy()
            b = split[c].astype(str).to_numpy()
            if not np.array_equal(a, b):
                raise RuntimeError(f"Metadata disagreement for column: {c}")

    if "binary_label" in meta.columns:
        if not np.array_equal(np.asarray(y, dtype=np.int64), meta["binary_label"].to_numpy(dtype=np.int64)):
            raise RuntimeError("y does not match metadata binary_label")

    required_cols = ["domain", "strict_split", "group_id"]
    for c in required_cols:
        if c not in meta.columns:
            raise RuntimeError(f"Missing metadata column: {c}")

    return DatasetBundle(X=X, y=y, meta=meta, features=features, data_dir=d)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def internal_indices(bundle: DatasetBundle, cfg: dict, split_name: str) -> np.ndarray:
    m = bundle.meta
    mask = m["domain"].isin(cfg["internal_domains"]) & (m["strict_split"] == split_name)
    return np.flatnonzero(mask.to_numpy())


def external_indices(bundle: DatasetBundle, domain: str) -> np.ndarray:
    m = bundle.meta
    mask = (m["domain"] == domain) & (m["strict_split"] == "external_test")
    return np.flatnonzero(mask.to_numpy())


def fit_scaler(X: np.ndarray, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Feature-wise scaler fitted only on declared training windows/time steps.
    arr = np.asarray(X[idx], dtype=np.float32)
    mean = arr.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = arr.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def transform(X: np.ndarray, idx: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((np.asarray(X[idx], dtype=np.float32) - mean[None, None, :]) / std[None, None, :]).astype(np.float32)


def _group_order_table(meta_sub: pd.DataFrame) -> pd.DataFrame:
    """One row per leakage-control group, ordered within each source file/episode.

    There is no defensible global clock across independent external files.  Therefore
    chronology is defined *within relative_path* and support/query assignment is made
    inside each episode without using labels.
    """
    rows = []
    for gid, g in meta_sub.groupby("group_id", sort=False):
        rel = str(g["relative_path"].iloc[0]) if "relative_path" in g.columns else "__single_episode__"
        block = float(g["block_id"].iloc[0]) if "block_id" in g.columns else 0.0
        row_start = float(g["row_start"].min()) if "row_start" in g.columns else 0.0
        row_end = float(g["row_end"].max()) if "row_end" in g.columns else row_start
        rows.append({"group_id": str(gid), "relative_path": rel, "block_id": block,
                     "row_start": row_start, "row_end": row_end, "n": int(len(g))})
    return (pd.DataFrame(rows)
            .sort_values(["relative_path", "block_id", "row_start", "group_id"], kind="stable")
            .reset_index(drop=True))


def make_external_partition(bundle: DatasetBundle, domain: str, support_fraction: float, gap_windows: int = 1) -> pd.DataFrame:
    """Label-blind chronological support/embargo/query split inside each external episode.

    Important distinction from the frozen *internal* split:
    ``group_id`` was created to keep complete blocks/files from crossing the original
    train/val/test/external_test partitions.  In the recovered Cyber/HIL metadata each
    independent external file is itself one frozen external block/group.  Therefore a
    second group-disjoint split *inside* external_test is impossible without assigning
    whole fault-condition files to only one side.

    For commissioning-style limited-target evaluation we instead split each independent
    ``relative_path`` chronologically at the window level:

        earliest windows -> support
        next >= ``gap_windows`` windows -> embargo
        remaining later windows -> query

    The split never consults class labels.  The embargo is automatically enlarged if
    necessary until the first query window starts strictly after the last support
    window ends, so support and query share no raw rows.  With the recovered design
    (window length 12, stride 6), one skipped window is normally sufficient.
    """
    if not (0.0 <= support_fraction < 1.0):
        raise ValueError("support_fraction must be in [0,1)")
    if gap_windows < 0:
        raise ValueError("gap_windows must be >= 0")

    idx = external_indices(bundle, domain)
    sub = bundle.meta.iloc[idx].copy()
    sub["global_index"] = idx
    sub["external_role"] = "query"
    sub["support_fraction_requested"] = float(support_fraction)
    sub["episode_id"] = sub["relative_path"].astype(str) if "relative_path" in sub.columns else "__single_episode__"

    if support_fraction == 0.0:
        sub["support_fraction_actual"] = 0.0
        sub["embargo_windows_used"] = 0
        return sub

    required = {"relative_path", "row_start", "row_end"}
    if not required.issubset(sub.columns):
        raise RuntimeError(f"External chronological partition requires metadata columns: {sorted(required)}")

    support_global: List[int] = []
    gap_global: List[int] = []
    embargo_used = {}

    for rel, ep in sub.groupby("relative_path", sort=False):
        ep = ep.sort_values(["row_start", "row_end", "global_index"], kind="stable").copy()
        n = len(ep)
        # Need at least one support and one query window plus the declared minimum embargo.
        if n < gap_windows + 2:
            continue

        n_support = int(round(n * float(support_fraction)))
        n_support = max(1, min(n_support, n - gap_windows - 1))
        s = ep.iloc[:n_support].copy()
        gap_end = n_support + gap_windows
        g = ep.iloc[n_support:gap_end].copy()
        q = ep.iloc[gap_end:].copy()

        # Enlarge embargo label-blindly until raw support/query rows are disjoint.
        while len(q) and float(q["row_start"].min()) <= float(s["row_end"].max()):
            g = pd.concat([g, q.iloc[[0]]], axis=0)
            q = q.iloc[1:].copy()
        if len(q) == 0:
            # Do not create an invalid all-support episode; leave it query-only.
            continue

        support_global.extend(s["global_index"].astype(int).tolist())
        gap_global.extend(g["global_index"].astype(int).tolist())
        embargo_used[str(rel)] = int(len(g))

    sub.loc[sub["global_index"].isin(set(support_global)), "external_role"] = "support"
    sub.loc[sub["global_index"].isin(set(gap_global)), "external_role"] = "gap"
    sub["support_fraction_actual"] = float((sub["external_role"] == "support").mean())
    sub["embargo_windows_used"] = sub["relative_path"].astype(str).map(embargo_used).fillna(0).astype(int)

    # Hard leakage/order assertions.  Sharing the original frozen group_id across
    # support/query is expected here because one external file == one frozen group.
    for rel, ep in sub.groupby("relative_path", sort=False):
        s = ep[ep["external_role"] == "support"]
        g = ep[ep["external_role"] == "gap"]
        q = ep[ep["external_role"] == "query"]
        if len(s) and len(q):
            if float(q["row_start"].min()) <= float(s["row_end"].max()):
                raise RuntimeError(f"Raw-row overlap/order violation between support/query in {domain}: {rel}")
            if len(g) == 0:
                raise RuntimeError(f"No embargo window between support/query in {domain}: {rel}")
            if float(g["row_start"].min()) <= float(s["row_start"].max()):
                raise RuntimeError(f"Embargo ordering violation after support in {domain}: {rel}")
            if float(q["row_start"].min()) <= float(g["row_start"].max()):
                raise RuntimeError(f"Query ordering violation after embargo in {domain}: {rel}")

    return sub

def binary_metrics(y_true: Sequence[int], prob: Sequence[float], threshold: float = 0.5) -> Dict[str, float]:
    """Binary metrics with an explicit two-class definition.

    Macro-F1 always averages the Normal (0) and Fault (1) classes, even when a
    resampled subset happens to contain one class.  Balanced accuracy / AUROC /
    PR-AUC are reported as NaN when y_true does not contain both classes.
    """
    y_true = np.asarray(y_true, dtype=int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    has_both = len(np.unique(y_true)) == 2
    normal_recall = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    fault_recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    bal = float((normal_recall + fault_recall) / 2.0) if has_both else np.nan
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": bal,
        "macro_f1": float(f1_score(y_true, pred, labels=[0, 1], average="macro", zero_division=0)),
        "normal_f1": float(f1_score(y_true, pred, labels=[0], average="macro", zero_division=0)),
        "fault_f1": float(f1_score(y_true, pred, labels=[1], average="macro", zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, prob)) if has_both else np.nan,
        "roc_auc": float(roc_auc_score(y_true, prob)) if has_both else np.nan,
        "brier": float(brier_score_loss(y_true, prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "false_alarms_per_1000": float(fp / max(tn + fp, 1) * 1000.0),
        "missed_faults_per_1000": float(fn / max(fn + tp, 1) * 1000.0),
    }
    return out

def expected_calibration_error(y_true: Sequence[int], prob: Sequence[float], n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    conf = np.maximum(p, 1 - p)
    pred = (p >= 0.5).astype(int)
    correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if hi < 1 else (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def apply_review_budget(y_true: Sequence[int], prob: Sequence[float], review_fraction: float) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    n = len(y)
    k = int(round(n * review_fraction))
    uncertainty = np.abs(p - 0.5)  # low = uncertain
    order = np.argsort(uncertainty)
    keep = np.ones(n, dtype=bool)
    if k > 0:
        keep[order[:k]] = False
    if keep.sum() == 0:
        return {"coverage": 0.0, "review_rate": 1.0, "auto_macro_f1": np.nan}
    m = binary_metrics(y[keep], p[keep])
    return {
        "coverage": float(keep.mean()),
        "review_rate": float(1.0 - keep.mean()),
        "auto_macro_f1": m["macro_f1"],
        "auto_normal_f1": m["normal_f1"],
        "auto_fault_f1": m["fault_f1"],
        "auto_balanced_accuracy": m["balanced_accuracy"],
        "false_alarms_per_1000": m["false_alarms_per_1000"],
        "missed_faults_per_1000": m["missed_faults_per_1000"],
    }


def risk_coverage_curve(y_true: Sequence[int], prob: Sequence[float], points: int = 101) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    rows = []
    for r in np.linspace(0, 0.8, points):
        d = apply_review_budget(y, p, float(r))
        rows.append({"review_rate_requested": float(r), **d})
    return pd.DataFrame(rows)


def temporal_median(prob: np.ndarray, meta_query: pd.DataFrame, window: int = 3) -> np.ndarray:
    if window <= 1:
        return np.asarray(prob, dtype=float).copy()
    out = np.asarray(prob, dtype=float).copy()
    tmp = meta_query.copy().reset_index(drop=True)
    tmp["_p"] = out
    group_col = "relative_path" if "relative_path" in tmp.columns else "domain"
    sort_cols = [c for c in [group_col, "row_start", "row_end"] if c in tmp.columns]
    tmp["_orig"] = np.arange(len(tmp))
    for _, g in tmp.sort_values(sort_cols, kind="stable").groupby(group_col, sort=False):
        sm = g["_p"].rolling(window=window, center=True, min_periods=1).median().to_numpy()
        out[g["_orig"].to_numpy()] = sm
    return out


def cluster_bootstrap_ci(meta: pd.DataFrame, y: np.ndarray, prob: np.ndarray, reps: int = 1000, seed: int = 2026) -> Dict[str, float]:
    if "group_id" not in meta.columns:
        raise ValueError("group_id required for cluster bootstrap")
    groups = meta["group_id"].astype(str).to_numpy()
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in sampled])
        vals.append(binary_metrics(y[idx], prob[idx])["macro_f1"])
    vals = np.asarray(vals, dtype=float)
    return {
        "macro_f1_ci_low": float(np.nanpercentile(vals, 2.5)),
        "macro_f1_ci_high": float(np.nanpercentile(vals, 97.5)),
    }
