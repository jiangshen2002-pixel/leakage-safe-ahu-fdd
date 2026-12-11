from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from enb110d_common import (
    load_config, load_dataset, internal_indices, external_indices,
    fit_scaler, transform,
)


def engineering_group(name: str) -> str:
    """Heuristic engineering grouping from the canonical feature name only.

    This is an interpretation aid for reviewer-facing summaries, not a replacement
    for the authoritative 110-feature list.  Unmatched features remain ``other``.
    """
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


def q(x, p):
    x = np.asarray(x, dtype=float)
    return float(np.nanquantile(x, p)) if len(x) else np.nan


def feature_stats(X: np.ndarray, j: int) -> dict:
    vals = np.asarray(X[:, :, j], dtype=float).reshape(-1)
    win_mean = np.asarray(X[:, :, j], dtype=float).mean(axis=1)
    win_std = np.asarray(X[:, :, j], dtype=float).std(axis=1)
    return {
        "mean_z": float(np.nanmean(vals)),
        "std_z": float(np.nanstd(vals, ddof=1)),
        "median_z": float(np.nanmedian(vals)),
        "q25_z": q(vals, .25),
        "q75_z": q(vals, .75),
        "p01_z": q(vals, .01),
        "p99_z": q(vals, .99),
        "min_z": float(np.nanmin(vals)),
        "max_z": float(np.nanmax(vals)),
        "median_abs_z": float(np.nanmedian(np.abs(vals))),
        "p95_abs_z": q(np.abs(vals), .95),
        "extreme_abs_z_gt6_rate": float(np.mean(np.abs(vals) > 6.0)),
        "extreme_abs_z_gt10_rate": float(np.mean(np.abs(vals) > 10.0)),
        "near_flat_window_rate": float(np.mean(win_std < 1e-6)),
        "window_mean_mean_z": float(np.nanmean(win_mean)),
        "window_mean_std_z": float(np.nanstd(win_mean, ddof=1)),
    }


def main():
    cfg = load_config()
    b = load_dataset(cfg, mmap=True, verify_sha=True)
    base = cfg["output_path"] / "01_domain_shift"
    out = cfg["output_path"] / "01b_domain_shift_feature_decomposition"
    out.mkdir(parents=True, exist_ok=True)

    train_idx = internal_indices(b, cfg, "train")
    test_idx = internal_indices(b, cfg, "test")
    mean, std = fit_scaler(b.X, train_idx)
    Xs = transform(b.X, test_idx, mean, std)

    drift_path = base / "feature_drift_110d.csv"
    if not drift_path.exists():
        raise FileNotFoundError(f"Run 01_domain_shift_audit.py first: {drift_path}")
    drift = pd.read_csv(drift_path)

    rows = []
    group_rows = []
    summary = {"scaler_fit": "internal_train_only", "domains": {}}

    src_stats = {j: feature_stats(Xs, j) for j in range(len(b.features))}

    for domain in cfg["external_domains"]:
        idx = external_indices(b, domain)
        Xt = transform(b.X, idx, mean, std)
        dt = drift[drift["domain"] == domain].copy().set_index("feature")
        domain_rows = []

        for j, name in enumerate(b.features):
            t = feature_stats(Xt, j)
            s = src_stats[j]
            d = dt.loc[name].to_dict() if name in dt.index else {}
            rec = {
                "domain": domain,
                "feature_index": j,
                "feature": name,
                "engineering_group": engineering_group(name),
                **{f"source_{k}": v for k, v in s.items()},
                **{f"target_{k}": v for k, v in t.items()},
                "wasserstein": float(d.get("wasserstein", np.nan)),
                "ks_stat": float(d.get("ks_stat", np.nan)),
                "smd": float(d.get("smd", np.nan)),
                "abs_smd": float(abs(d.get("smd", np.nan))) if pd.notna(d.get("smd", np.nan)) else np.nan,
                "wasserstein_normal": float(d.get("wasserstein_normal", np.nan)),
                "wasserstein_fault": float(d.get("wasserstein_fault", np.nan)),
                "ks_normal": float(d.get("ks_normal", np.nan)),
                "ks_fault": float(d.get("ks_fault", np.nan)),
            }
            rec["flag_target_extreme_gt6_ge_5pct"] = bool(rec["target_extreme_abs_z_gt6_rate"] >= 0.05)
            rec["flag_abs_smd_ge_2"] = bool(pd.notna(rec["abs_smd"]) and rec["abs_smd"] >= 2.0)
            domain_rows.append(rec)
            rows.append(rec)

        ddf = pd.DataFrame(domain_rows)
        ddf.to_csv(out / f"feature_distribution_decomposition__{domain}.csv", index=False)
        ddf.nlargest(20, "target_extreme_abs_z_gt6_rate").to_csv(out / f"TOP20_extreme_z_features__{domain}.csv", index=False)
        ddf.nlargest(20, "abs_smd").to_csv(out / f"TOP20_abs_smd_features__{domain}.csv", index=False)
        ddf.nlargest(20, "wasserstein").to_csv(out / f"TOP20_wasserstein_features__{domain}.csv", index=False)
        ddf.nlargest(20, "target_near_flat_window_rate").to_csv(out / f"TOP20_near_flat_features__{domain}.csv", index=False)

        grp = (ddf.groupby("engineering_group", dropna=False)
               .agg(feature_n=("feature", "count"),
                    mean_abs_smd=("abs_smd", "mean"),
                    median_abs_smd=("abs_smd", "median"),
                    mean_wasserstein=("wasserstein", "mean"),
                    median_wasserstein=("wasserstein", "median"),
                    mean_target_extreme_gt6_rate=("target_extreme_abs_z_gt6_rate", "mean"),
                    max_target_extreme_gt6_rate=("target_extreme_abs_z_gt6_rate", "max"),
                    mean_target_near_flat_rate=("target_near_flat_window_rate", "mean"))
               .reset_index())
        grp.insert(0, "domain", domain)
        group_rows.extend(grp.to_dict("records"))

        summary["domains"][domain] = {
            "feature_n": int(len(ddf)),
            "features_extreme_gt6_ge_5pct_n": int(ddf["flag_target_extreme_gt6_ge_5pct"].sum()),
            "features_abs_smd_ge_2_n": int(ddf["flag_abs_smd_ge_2"].sum()),
            "top5_extreme_z_features": ddf.nlargest(5, "target_extreme_abs_z_gt6_rate")[
                ["feature", "engineering_group", "target_extreme_abs_z_gt6_rate"]
            ].to_dict("records"),
            "top5_abs_smd_features": ddf.nlargest(5, "abs_smd")[["feature", "engineering_group", "abs_smd"]].to_dict("records"),
            "top5_wasserstein_features": ddf.nlargest(5, "wasserstein")[["feature", "engineering_group", "wasserstein"]].to_dict("records"),
        }

    all_df = pd.DataFrame(rows)
    all_df.to_csv(out / "feature_distribution_decomposition_all.csv", index=False)
    pd.DataFrame(group_rows).to_csv(out / "engineering_group_shift_summary.csv", index=False)
    (out / "DOMAIN_SHIFT_FEATURE_AUDIT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    cols = ["domain", "feature", "engineering_group", "target_extreme_abs_z_gt6_rate", "abs_smd", "wasserstein", "target_near_flat_window_rate"]
    print(all_df.sort_values(["domain", "target_extreme_abs_z_gt6_rate"], ascending=[True, False]).groupby("domain").head(10)[cols].to_string(index=False))
    print("DOMAIN SHIFT FEATURE DECOMPOSITION PASS")


if __name__ == "__main__":
    main()
