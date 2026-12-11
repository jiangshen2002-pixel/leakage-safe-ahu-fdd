from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from enb110d_common import (
    load_config, load_dataset, internal_indices, external_indices, fit_scaler, transform
)


# -----------------------------
# Reviewer-facing helper logic
# -----------------------------
def engineering_group(name: str) -> str:
    s = str(name).lower()
    rules = [
        ("temperature", r"temp|temperature|\btsa\b|\btra\b|\btoa\b|\btma\b|\btchw|\bthw"),
        ("flow", r"flow|airflow|air_flow|waterflow|water_flow|cfm|gpm|mass.?flow"),
        ("pressure", r"press|pressure|static|differential.?p|\bdp\b"),
        ("damper", r"damper|dmp|oad|rad|mad"),
        ("valve", r"valve|vlv|vav"),
        ("fan", r"fan|speed|rpm|vfd"),
        ("power_energy", r"power|energy|kw|kwh|watt|current|amp|volt"),
        ("humidity", r"humid|rh\b|dew"),
        ("setpoint_control", r"setpoint|set.?point|\bsp\b|command|cmd|control|signal|status|mode|enable"),
        ("coil", r"coil|chw|hot.?water|cold.?water"),
    ]
    for group, pattern in rules:
        if re.search(pattern, s):
            return group
    return "other"


def is_explicit_binary_feature(name: str) -> bool:
    """Only enforce a hard [0,1] semantic check when the feature name explicitly says so."""
    s = str(name).lower().replace(" ", "")
    explicit_patterns = [
        r"\(0:off,1:on\)", r"\(0:closed,1:open\)", r"\(0:disable[d]?,1:enable[d]?\)",
        r"\(0:no,1:yes\)", r"\(0:false,1:true\)",
    ]
    return any(re.search(p, s) for p in explicit_patterns)


def safe_quantile(x: np.ndarray, p: float) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return np.nan
    return float(np.nanquantile(x, p))


def raw_feature_stats(X: np.ndarray, j: int) -> dict:
    arr2 = np.asarray(X[:, :, j], dtype=np.float64)
    vals = arr2.reshape(-1)
    finite = np.isfinite(vals)
    fv = vals[finite]
    if fv.size == 0:
        return {
            "n_scalar": int(vals.size), "nonfinite_rate": 1.0,
            "mean": np.nan, "std": np.nan, "median": np.nan,
            "q25": np.nan, "q75": np.nan, "iqr": np.nan,
            "p01": np.nan, "p99": np.nan, "min": np.nan, "max": np.nan,
            "zero_rate": np.nan, "near_flat_window_rate": np.nan,
            "window_mean_std": np.nan,
        }
    win_std = np.nanstd(arr2, axis=1)
    win_mean = np.nanmean(arr2, axis=1)
    q25 = safe_quantile(fv, .25)
    q75 = safe_quantile(fv, .75)
    return {
        "n_scalar": int(vals.size),
        "nonfinite_rate": float(1.0 - finite.mean()),
        "mean": float(np.mean(fv)),
        "std": float(np.std(fv, ddof=1)) if fv.size > 1 else 0.0,
        "median": float(np.median(fv)),
        "q25": q25,
        "q75": q75,
        "iqr": float(q75 - q25),
        "p01": safe_quantile(fv, .01),
        "p99": safe_quantile(fv, .99),
        "min": float(np.min(fv)),
        "max": float(np.max(fv)),
        "zero_rate": float(np.mean(np.isclose(fv, 0.0, atol=1e-12))),
        "near_flat_window_rate": float(np.mean(win_std < 1e-8)),
        "window_mean_std": float(np.nanstd(win_mean, ddof=1)) if len(win_mean) > 1 else 0.0,
    }


def one_feature_domain_separability_auc(source_window_mean: np.ndarray, target_window_mean: np.ndarray) -> float:
    xs = np.asarray(source_window_mean, dtype=float)
    xt = np.asarray(target_window_mean, dtype=float)
    good_s = np.isfinite(xs)
    good_t = np.isfinite(xt)
    xs, xt = xs[good_s], xt[good_t]
    if xs.size == 0 or xt.size == 0:
        return np.nan
    vals = np.r_[xs, xt]
    if np.nanstd(vals) < 1e-15:
        return 0.5
    y = np.r_[np.zeros(xs.size, dtype=int), np.ones(xt.size, dtype=int)]
    p = np.r_[xs, xt]
    try:
        auc = float(roc_auc_score(y, p))
        return max(auc, 1.0 - auc)
    except Exception:
        return np.nan


def target_outside_source_range_rate(source_vals: np.ndarray, target_vals: np.ndarray) -> float:
    s = np.asarray(source_vals, dtype=float)
    t = np.asarray(target_vals, dtype=float)
    s = s[np.isfinite(s)]
    t = t[np.isfinite(t)]
    if s.size == 0 or t.size == 0:
        return np.nan
    lo, hi = float(np.min(s)), float(np.max(s))
    tol = 1e-9 * max(1.0, abs(lo), abs(hi))
    return float(np.mean((t < lo - tol) | (t > hi + tol)))


def binary_out_of_range_rate(vals: np.ndarray) -> float:
    x = np.asarray(vals, dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.mean((x < -0.05) | (x > 1.05)))


def classify_feature(rec: dict) -> Tuple[str, List[str], List[str]]:
    hard: List[str] = []
    warn: List[str] = []

    if rec["source_nonfinite_rate"] > 0 or rec["target_nonfinite_rate"] > 0:
        hard.append("nonfinite_values_after_reconstruction")

    if rec["explicit_binary_semantics"]:
        if rec["source_binary_out_of_range_rate"] > 0.001 or rec["target_binary_out_of_range_rate"] > 0.001:
            hard.append("explicit_binary_feature_outside_0_1_range")

    source_scale = max(abs(rec["source_mean"]), abs(rec["source_median"]), 1.0)
    source_near_zero_var = (
        rec["source_std"] < 1e-8 or
        rec["source_iqr"] < 1e-8 or
        (rec["source_std"] / source_scale) < 1e-10
    )
    target_scale = max(abs(rec["target_mean"]), abs(rec["target_median"]), 1.0)
    target_near_zero_var = (
        rec["target_std"] < 1e-8 or
        rec["target_iqr"] < 1e-8 or
        (rec["target_std"] / target_scale) < 1e-10
    )

    if source_near_zero_var:
        warn.append("near_zero_source_variance")
    if target_near_zero_var:
        warn.append("near_zero_target_variance")

    zero_rate_gap = abs(rec["source_zero_rate"] - rec["target_zero_rate"])
    if zero_rate_gap >= 0.90:
        warn.append("extreme_zero_pattern_difference")

    if rec["target_extreme_abs_z_gt6_rate"] >= 0.25:
        warn.append("extreme_target_shift_gt6sd_ge25pct")
    elif rec["target_extreme_abs_z_gt6_rate"] >= 0.05:
        warn.append("large_target_shift_gt6sd_ge5pct")

    if rec["target_outside_source_range_rate"] >= 0.95:
        warn.append("target_almost_entirely_outside_source_range")

    if (
        rec["one_feature_domain_separability_auc"] >= 0.995 and
        (source_near_zero_var or target_near_zero_var or zero_rate_gap >= 0.90 or rec["target_outside_source_range_rate"] >= 0.95)
    ):
        warn.append("possible_single_feature_domain_identifier")

    if hard:
        status = "FAIL_MAPPING_OR_UNIT_SUSPECT"
    elif "possible_single_feature_domain_identifier" in warn:
        status = "WARN_POSSIBLE_DOMAIN_IDENTIFIER"
    elif source_near_zero_var:
        status = "WARN_NEAR_ZERO_SOURCE_VARIANCE"
    elif any(x.startswith("extreme_target_shift") or x.startswith("large_target_shift") for x in warn):
        status = "WARN_EXTREME_PHYSICAL_OR_STRUCTURAL_SHIFT"
    else:
        status = "PASS_NO_STRUCTURAL_RED_FLAG"
    return status, hard, warn


# ---------------------------------------
# Optional provenance / raw-source checks
# ---------------------------------------
def iter_candidate_assets(root: Path, max_depth: int = 4, max_files: int = 250):
    key = re.compile(r"feature|canonical|mapping|manifest|crosswalk", re.I)
    allowed = {".csv", ".tsv", ".json", ".txt"}
    root = root.resolve()
    count = 0
    for cur, dirs, files in os.walk(root):
        pcur = Path(cur)
        try:
            depth = len(pcur.relative_to(root).parts)
        except Exception:
            depth = 999
        if depth >= max_depth:
            dirs[:] = []
        # prune obvious bulky model/result folders that cannot be provenance mapping assets
        dirs[:] = [d for d in dirs if d not in {"__pycache__", ".git"}]
        for fn in files:
            p = pcur / fn
            if p.suffix.lower() not in allowed or not key.search(fn):
                continue
            yield p
            count += 1
            if count >= max_files:
                return


def mapping_asset_coverage(cfg: dict, features: List[str], out: Path) -> pd.DataFrame:
    roots = [cfg["data_path"], cfg["project_root_path"]]
    seen = set()
    rows = []
    fset = set(map(str, features))
    for root in roots:
        if not root.exists():
            continue
        for p in iter_candidate_assets(root):
            rp = str(p.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            try:
                if p.stat().st_size > 100 * 1024 * 1024:
                    continue
                suffix = p.suffix.lower()
                matched = set()
                columns = []
                if suffix in {".csv", ".tsv"}:
                    sep = "\t" if suffix == ".tsv" else ","
                    df = pd.read_csv(p, sep=sep, nrows=100000, low_memory=False)
                    columns = [str(c) for c in df.columns]
                    # match feature names appearing either as column headers or cell values
                    matched.update(fset.intersection(columns))
                    for c in df.columns:
                        if df[c].dtype == object or "string" in str(df[c].dtype):
                            vals = set(df[c].dropna().astype(str).unique().tolist())
                            matched.update(fset.intersection(vals))
                else:
                    txt = p.read_text(encoding="utf-8", errors="ignore")[:20_000_000]
                    matched = {f for f in features if str(f) in txt}
                name_lower = p.name.lower()
                asset_kind = (
                    "mapping_or_crosswalk" if any(k in name_lower for k in ["mapping", "crosswalk", "canonical"]) else
                    "manifest_or_feature_list"
                )
                rows.append({
                    "path": str(p),
                    "asset_kind": asset_kind,
                    "size_bytes": int(p.stat().st_size),
                    "matched_canonical_feature_n": int(len(matched)),
                    "coverage_fraction": float(len(matched) / max(len(features), 1)),
                    "columns": " | ".join(columns[:30]),
                })
            except Exception as e:
                rows.append({
                    "path": str(p), "asset_kind": "read_error", "size_bytes": int(p.stat().st_size),
                    "matched_canonical_feature_n": 0, "coverage_fraction": 0.0,
                    "columns": f"ERROR:{type(e).__name__}:{e}"
                })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["coverage_fraction", "asset_kind", "path"], ascending=[False, True, True])
    df.to_csv(out / "provenance_asset_inventory_and_feature_coverage.csv", index=False)
    return df


def raw_roots(cfg: dict) -> List[Path]:
    roots: List[Path] = []
    env = os.environ.get("ENB_RAW_ROOTS", "")
    for token in env.split(os.pathsep):
        if token.strip():
            roots.append(Path(token.strip()))
    roots.extend([
        cfg["project_root_path"],
        cfg["project_root_path"].parent,
        Path("/cloud/JiangShen"),
    ])
    out = []
    seen = set()
    for r in roots:
        try:
            rr = r.resolve()
        except Exception:
            rr = r
        if str(rr) not in seen and rr.exists():
            out.append(rr)
            seen.add(str(rr))
    return out


def resolve_raw_file(relative_path: str, roots: List[Path]) -> Path | None:
    rel = Path(str(relative_path))
    if rel.is_absolute() and rel.exists():
        return rel
    for root in roots:
        candidates = [root / rel]
        # only a cheap basename check at a few common shallow locations; no recursive full-cloud search
        candidates.extend([
            root / rel.name,
            root / "data" / rel,
            root / "01_data_raw" / rel,
            root / "02_data_raw" / rel,
            root / "03_data_raw" / rel,
        ])
        for c in candidates:
            if c.exists() and c.is_file():
                return c
    return None


def external_raw_header_and_value_audit(bundle, cfg: dict, feature_df: pd.DataFrame, out: Path) -> pd.DataFrame:
    if "relative_path" not in bundle.meta.columns:
        return pd.DataFrame()
    roots = raw_roots(cfg)
    # focus value-level provenance on the most suspicious HIL features plus explicit binary channels
    ranked = feature_df.copy()
    ranked["rank_score"] = (
        ranked["target_extreme_abs_z_gt6_rate"].fillna(0) * 10 +
        ranked["target_outside_source_range_rate"].fillna(0) * 5 +
        (ranked["one_feature_domain_separability_auc"].fillna(.5) - .5) * 4
    )
    suspect_features = set(ranked.nlargest(30, "rank_score")["feature"].astype(str))
    suspect_features.update(ranked.loc[ranked["explicit_binary_semantics"], "feature"].astype(str).tolist())
    f_to_j = {str(f): j for j, f in enumerate(bundle.features)}

    rows = []
    for domain in cfg["external_domains"]:
        idx = external_indices(bundle, domain)
        meta = bundle.meta.iloc[idx].copy()
        meta["global_index"] = idx
        for rel, gm in meta.groupby("relative_path", sort=False):
            raw_path = resolve_raw_file(str(rel), roots)
            rec = {
                "domain": domain,
                "relative_path": str(rel),
                "resolved_raw_path": str(raw_path) if raw_path else "",
                "resolved": bool(raw_path),
                "canonical_exact_header_match_n": 0,
                "suspect_exact_header_match_n": 0,
                "sampled_value_comparison_n": 0,
                "sampled_value_max_abs_diff": np.nan,
            }
            if raw_path is None or raw_path.suffix.lower() != ".csv":
                rows.append(rec)
                continue
            try:
                header = pd.read_csv(raw_path, nrows=0).columns.astype(str).tolist()
                hset = set(header)
                rec["canonical_exact_header_match_n"] = int(sum(f in hset for f in bundle.features))
                exact_suspects = sorted(suspect_features.intersection(hset))
                rec["suspect_exact_header_match_n"] = int(len(exact_suspects))
                # Value-level spot check only for exact-name columns and directly addressable raw rows.
                if exact_suspects and {"row_start", "row_end"}.issubset(gm.columns):
                    use = exact_suspects[:20]
                    rdf = pd.read_csv(raw_path, usecols=use)
                    diffs = []
                    checked = 0
                    for _, mr in gm.sort_values("row_start").head(20).iterrows():
                        gi = int(mr["global_index"])
                        rs, re_ = int(mr["row_start"]), int(mr["row_end"])
                        if re_ - rs + 1 != bundle.X.shape[1] or rs < 0 or re_ >= len(rdf):
                            continue
                        for f in use:
                            vals = pd.to_numeric(rdf[f].iloc[rs:re_ + 1], errors="coerce").to_numpy(dtype=float)
                            if len(vals) != bundle.X.shape[1] or not np.all(np.isfinite(vals)):
                                continue
                            xvals = np.asarray(bundle.X[gi, :, f_to_j[f]], dtype=float)
                            diffs.append(float(np.max(np.abs(vals - xvals))))
                            checked += 1
                    rec["sampled_value_comparison_n"] = int(checked)
                    rec["sampled_value_max_abs_diff"] = float(max(diffs)) if diffs else np.nan
            except Exception as e:
                rec["error"] = f"{type(e).__name__}:{e}"
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(out / "external_raw_csv_header_and_value_spotcheck.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-pass", action="store_true",
                    help="Exit non-zero unless the gate is PASS. REVIEW_REQUIRED can be manually overridden with ENB_ALLOW_REVIEWED_WARNINGS=1; FAIL cannot.")
    args = ap.parse_args()

    cfg = load_config()
    b = load_dataset(cfg, mmap=True, verify_sha=True)
    out = cfg["output_path"] / "01c_pre_full_feature_provenance_gate"
    out.mkdir(parents=True, exist_ok=True)

    train_idx = internal_indices(b, cfg, "train")
    test_idx = internal_indices(b, cfg, "test")
    mean, std_used = fit_scaler(b.X, train_idx)

    X_source_train = np.asarray(b.X[train_idx], dtype=np.float32)
    X_source_test = np.asarray(b.X[test_idx], dtype=np.float32)
    Z_source_train = transform(b.X, train_idx, mean, std_used)

    rows = []
    for domain in cfg["external_domains"]:
        tidx = external_indices(b, domain)
        X_target = np.asarray(b.X[tidx], dtype=np.float32)
        Z_target = transform(b.X, tidx, mean, std_used)

        for j, feature in enumerate(b.features):
            s = raw_feature_stats(X_source_train, j)
            st = raw_feature_stats(X_source_test, j)
            t = raw_feature_stats(X_target, j)

            zs = np.asarray(Z_source_train[:, :, j], dtype=float).reshape(-1)
            zt = np.asarray(Z_target[:, :, j], dtype=float).reshape(-1)
            swm = np.asarray(X_source_train[:, :, j], dtype=float).mean(axis=1)
            twm = np.asarray(X_target[:, :, j], dtype=float).mean(axis=1)
            source_vals = np.asarray(X_source_train[:, :, j], dtype=float).reshape(-1)
            target_vals = np.asarray(X_target[:, :, j], dtype=float).reshape(-1)

            explicit_binary = is_explicit_binary_feature(feature)
            rec = {
                "domain": domain,
                "feature_index": j,
                "feature": str(feature),
                "engineering_group": engineering_group(feature),
                "explicit_binary_semantics": explicit_binary,
                **{f"source_{k}": v for k, v in s.items()},
                **{f"source_test_{k}": v for k, v in st.items()},
                **{f"target_{k}": v for k, v in t.items()},
                "scaler_mean_internal_train_only": float(mean[j]),
                "scaler_std_used_internal_train_only": float(std_used[j]),
                "source_extreme_abs_z_gt6_rate": float(np.mean(np.abs(zs[np.isfinite(zs)]) > 6.0)) if np.isfinite(zs).any() else np.nan,
                "target_extreme_abs_z_gt6_rate": float(np.mean(np.abs(zt[np.isfinite(zt)]) > 6.0)) if np.isfinite(zt).any() else np.nan,
                "target_extreme_abs_z_gt10_rate": float(np.mean(np.abs(zt[np.isfinite(zt)]) > 10.0)) if np.isfinite(zt).any() else np.nan,
                "target_outside_source_range_rate": target_outside_source_range_rate(source_vals, target_vals),
                "one_feature_domain_separability_auc": one_feature_domain_separability_auc(swm, twm),
                "source_binary_out_of_range_rate": binary_out_of_range_rate(source_vals) if explicit_binary else 0.0,
                "target_binary_out_of_range_rate": binary_out_of_range_rate(target_vals) if explicit_binary else 0.0,
                "median_shift_raw": float(t["median"] - s["median"]),
                "mean_shift_raw": float(t["mean"] - s["mean"]),
            }
            status, hard, warn = classify_feature(rec)
            rec["gate_status"] = status
            rec["hard_fail_reasons"] = "|".join(hard)
            rec["warning_reasons"] = "|".join(warn)
            rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out / "feature_pre_full_gate_all.csv", index=False)

    # Reviewer-facing ranked outputs.
    for domain in cfg["external_domains"]:
        d = df[df["domain"] == domain].copy()
        d["rank_score"] = (
            d["target_extreme_abs_z_gt6_rate"].fillna(0) * 10 +
            d["target_outside_source_range_rate"].fillna(0) * 5 +
            (d["one_feature_domain_separability_auc"].fillna(.5) - .5) * 4 +
            d["gate_status"].str.startswith("FAIL").astype(int) * 100
        )
        d.nlargest(30, "rank_score").to_csv(out / f"TOP30_pre_full_suspects__{domain}.csv", index=False)
        d[d["gate_status"].str.startswith("FAIL")].to_csv(out / f"HARD_FAIL_features__{domain}.csv", index=False)
        d[d["gate_status"].str.startswith("WARN")].to_csv(out / f"WARNING_features__{domain}.csv", index=False)

    group_summary = (df.groupby(["domain", "engineering_group"], dropna=False)
                     .agg(feature_n=("feature", "count"),
                          hard_fail_n=("gate_status", lambda s: int(s.astype(str).str.startswith("FAIL").sum())),
                          warning_n=("gate_status", lambda s: int(s.astype(str).str.startswith("WARN").sum())),
                          max_extreme_gt6_rate=("target_extreme_abs_z_gt6_rate", "max"),
                          median_extreme_gt6_rate=("target_extreme_abs_z_gt6_rate", "median"),
                          max_one_feature_domain_auc=("one_feature_domain_separability_auc", "max"),
                          median_outside_source_range_rate=("target_outside_source_range_rate", "median"))
                     .reset_index())
    group_summary.to_csv(out / "engineering_group_pre_full_gate_summary.csv", index=False)

    prov = mapping_asset_coverage(cfg, b.features, out)
    raw_audit = external_raw_header_and_value_audit(b, cfg, df, out)

    hard_fail_n = int(df["gate_status"].str.startswith("FAIL").sum())
    warning_n = int(df["gate_status"].str.startswith("WARN").sum())
    domain_identifier_warn_n = int((df["gate_status"] == "WARN_POSSIBLE_DOMAIN_IDENTIFIER").sum())

    mapping_like = prov[prov["asset_kind"] == "mapping_or_crosswalk"] if len(prov) else pd.DataFrame()
    best_mapping_cov = float(mapping_like["coverage_fraction"].max()) if len(mapping_like) else 0.0
    resolved_raw_n = int(raw_audit["resolved"].sum()) if len(raw_audit) and "resolved" in raw_audit.columns else 0
    sampled_raw_compare_n = int(raw_audit["sampled_value_comparison_n"].sum()) if len(raw_audit) and "sampled_value_comparison_n" in raw_audit.columns else 0
    sampled_raw_max_diff = float(raw_audit["sampled_value_max_abs_diff"].max()) if len(raw_audit) and raw_audit["sampled_value_max_abs_diff"].notna().any() else np.nan

    if hard_fail_n > 0:
        decision = "FAIL"
    elif warning_n > 0:
        decision = "REVIEW_REQUIRED"
    else:
        decision = "PASS"

    summary = {
        "decision": decision,
        "data_sha_verified": True,
        "X_shape": list(map(int, b.X.shape)),
        "internal_train_n": int(len(train_idx)),
        "hard_fail_feature_domain_rows_n": hard_fail_n,
        "warning_feature_domain_rows_n": warning_n,
        "possible_single_feature_domain_identifier_rows_n": domain_identifier_warn_n,
        "best_mapping_or_crosswalk_feature_coverage": best_mapping_cov,
        "resolved_external_raw_csv_file_n": resolved_raw_n,
        "sampled_raw_value_comparison_n": sampled_raw_compare_n,
        "sampled_raw_value_max_abs_diff": sampled_raw_max_diff,
        "important_interpretation": [
            "Zero-rate and nonfinite-rate are measured after the controlled reconstruction; original missingness cannot be inferred from X alone.",
            "A warning is not evidence of an error. It marks a feature whose extreme shift could act as a domain identifier and therefore requires provenance/engineering review before the five-seed run.",
            "A hard FAIL is reserved for reconstructed nonfinite values or explicit semantic range violations such as a feature named '(0: off, 1: on)' taking values outside approximately [0,1].",
            "Raw-source header/value spot checks are opportunistic. Set ENB_RAW_ROOTS to colon-separated original CSV roots if the automatic shallow resolver cannot find them.",
        ],
    }
    (out / "PRE_FULL_FEATURE_GATE.json").write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")

    # Human-readable report.
    report = [
        "ENB110D PRE-FULL FEATURE / PROVENANCE GATE",
        "=" * 48,
        f"Decision: {decision}",
        f"Hard-fail feature-domain rows: {hard_fail_n}",
        f"Warning feature-domain rows: {warning_n}",
        f"Possible single-feature domain identifiers: {domain_identifier_warn_n}",
        f"Best mapping/crosswalk feature coverage: {best_mapping_cov:.3f}",
        f"Resolved external raw CSV files: {resolved_raw_n}",
        f"Sampled exact raw-value comparisons: {sampled_raw_compare_n}",
        f"Sampled max abs difference: {sampled_raw_max_diff}",
        "",
        "Top HIL rows by extreme-z / domain-identification risk:",
    ]
    hil = df[df["domain"] == "08_G36-HIL"].copy()
    hil["rank_score"] = (
        hil["target_extreme_abs_z_gt6_rate"].fillna(0) * 10 +
        hil["target_outside_source_range_rate"].fillna(0) * 5 +
        (hil["one_feature_domain_separability_auc"].fillna(.5) - .5) * 4 +
        hil["gate_status"].str.startswith("FAIL").astype(int) * 100
    )
    cols = [
        "feature", "engineering_group", "gate_status", "source_mean", "source_std", "source_zero_rate",
        "target_mean", "target_std", "target_zero_rate", "target_extreme_abs_z_gt6_rate",
        "target_outside_source_range_rate", "one_feature_domain_separability_auc",
        "hard_fail_reasons", "warning_reasons"
    ]
    report.append(hil.nlargest(20, "rank_score")[cols].to_string(index=False))
    report.append("")
    report.append(f"PRE_FULL FEATURE GATE {decision}")
    (out / "PRE_FULL_FEATURE_GATE_REPORT.txt").write_text("\n".join(report), encoding="utf-8")

    print("\n".join(report))

    if args.require_pass:
        if decision == "FAIL":
            raise SystemExit(3)
        if decision == "REVIEW_REQUIRED":
            if os.environ.get("ENB_ALLOW_REVIEWED_WARNINGS", "0") == "1":
                print("REVIEW_REQUIRED manually acknowledged via ENB_ALLOW_REVIEWED_WARNINGS=1; guarded full run may proceed.")
            else:
                print("Guarded full run blocked: review warnings first. After scientific review, set ENB_ALLOW_REVIEWED_WARNINGS=1 to acknowledge warnings. Hard FAIL cannot be overridden.")
                raise SystemExit(4)


if __name__ == "__main__":
    main()
