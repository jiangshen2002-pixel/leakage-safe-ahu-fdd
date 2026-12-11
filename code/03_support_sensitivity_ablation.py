from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from enb110d_common import (
    load_config, load_dataset, fit_scaler, internal_indices, transform,
    make_external_partition, binary_metrics, expected_calibration_error,
    temporal_median, apply_review_budget, risk_coverage_curve, cluster_bootstrap_ci,
)
from enb110d_models import Classifier, build_encoder


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


@torch.no_grad()
def predict_embed(model, X, device, batch=512):
    model.eval(); ps=[]; zs=[]
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[i:i+batch], dtype=np.float32)).to(device)
        logits, z = model(xb)
        ps.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())
        zs.append(z.cpu().numpy())
    return np.concatenate(ps), np.concatenate(zs)


def load_gru_checkpoint(path, device, cfg):
    obj = torch.load(path, map_location=device, weights_only=False)
    model = Classifier(build_encoder("gru", 110, cfg["hidden_dim"], cfg["dropout"]), cfg["hidden_dim"]).to(device)
    model.load_state_dict(obj["state_dict"]); model.eval()
    return model, float(obj["threshold"])


def fit_adapter(z, y, C=0.2):
    y = np.asarray(y, int)
    if len(np.unique(y)) < 2:
        return None
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", solver="liblinear")
    clf.fit(z, y)
    return clf


def aurc_from_curve(df):
    d = df.dropna(subset=["coverage", "auto_macro_f1"]).sort_values("coverage")
    if len(d) < 2:
        return np.nan
    return float(np.trapezoid(d["auto_macro_f1"], d["coverage"]) /
                 (d["coverage"].max() - d["coverage"].min() + 1e-12))


def reliability_table(y_true, prob, n_bins=10):
    """Reliability data for audit/figures; no query-label calibration is fitted."""
    y = np.asarray(y_true, int)
    p = np.asarray(prob, float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        rows.append({
            "bin": i,
            "lower": float(lo),
            "upper": float(hi),
            "n": int(mask.sum()),
            "mean_predicted_fault_probability": float(np.mean(p[mask])) if mask.any() else np.nan,
            "observed_fault_fraction": float(np.mean(y[mask])) if mask.any() else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    args = parse_args(); cfg = load_config(); b = load_dataset(cfg, mmap=True, verify_sha=True)
    out = cfg["output_path"] / "03_support_ablation"; out.mkdir(parents=True, exist_ok=True)
    core = cfg["output_path"] / "02_core_models"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = cfg["seeds"][:1] if args.smoke else cfg["seeds"]
    fracs = cfg["support_fractions"][:3] if args.smoke else cfg["support_fractions"]
    tri = internal_indices(b, cfg, "train"); mean, std = fit_scaler(b.X, tri)

    checkpoints = []
    for seed in seeds:
        p = core / f"checkpoint__gru__seed{seed}.pt"
        if not p.exists():
            raise FileNotFoundError(f"Missing GRU checkpoint: {p}. Run 02_train_core_models.py first.")
        checkpoints.append((seed, p))

    all_rows = []
    review_rows = []
    pred_dir = out / "predictions"; pred_dir.mkdir(exist_ok=True)
    rel_dir = out / "reliability"; rel_dir.mkdir(exist_ok=True)
    rc_dir = out / "risk_coverage"; rc_dir.mkdir(exist_ok=True)

    # Deliberate V1.3 policy: calibration is assessed (ECE/Brier/reliability tables),
    # but no target-query calibration transform is fitted.  The unstable support-only
    # Platt stage from V1.2 is removed from the main deployment chain.
    stages_for_review = {"target_repr_adapter", "plus_temporal_median"}

    for domain in cfg["external_domains"]:
        for frac in fracs:
            part = make_external_partition(b, domain, float(frac), cfg["external_gap_windows"])
            sup = part[part.external_role == "support"]
            qry = part[part.external_role == "query"]
            si = sup.global_index.to_numpy(int); qi = qry.global_index.to_numpy(int)
            Xs = transform(b.X, si, mean, std); Xq = transform(b.X, qi, mean, std)
            ys = np.asarray(b.y[si], int); yq = np.asarray(b.y[qi], int)

            if frac > 0 and len(np.unique(ys)) < 2:
                vals, cnts = np.unique(ys, return_counts=True)
                raise RuntimeError(f"{domain} support={frac:.2f} has a single class: {dict(zip(vals.tolist(), cnts.tolist()))}")
            if len(np.unique(yq)) < 2:
                vals, cnts = np.unique(yq, return_counts=True)
                raise RuntimeError(f"{domain} support={frac:.2f} query has a single class: {dict(zip(vals.tolist(), cnts.tolist()))}")

            actual_frac = float(len(si) / max(len(part), 1))
            source_q = []; adapt_q = []; adapter_status = []
            for seed, ck in checkpoints:
                model, _ = load_gru_checkpoint(ck, device, cfg)
                _, zs = predict_embed(model, Xs, device)
                pq, zq = predict_embed(model, Xq, device)
                source_q.append(pq)
                adapter = fit_adapter(zs, ys, C=0.2)
                if adapter is None:
                    aq = pq.copy(); adapter_status.append("fallback_single_class_support")
                else:
                    aq = adapter.predict_proba(zq)[:, 1]; adapter_status.append("fit")
                adapt_q.append(aq)

            p_source = np.mean(np.vstack(source_q), axis=0)
            p_adapter = np.mean(np.vstack(adapt_q), axis=0)
            p_smooth = temporal_median(p_adapter, qry.reset_index(drop=True), cfg["temporal_median_window"])

            stages = [
                ("source_seed_ensemble", p_source),
                ("target_repr_adapter", p_adapter),
                ("plus_temporal_median", p_smooth),
            ]

            for stage, p in stages:
                m = binary_metrics(yq, p, 0.5)
                m["ece"] = expected_calibration_error(yq, p)
                ci = cluster_bootstrap_ci(
                    qry.reset_index(drop=True), yq, p,
                    reps=(100 if args.smoke else cfg["bootstrap_reps"]), seed=2026,
                )
                rc = risk_coverage_curve(yq, p, points=81)
                score = aurc_from_curve(rc)
                all_rows.append({
                    "domain": domain,
                    "support_fraction": frac,
                    "support_fraction_actual": actual_frac,
                    "support_n": len(si),
                    "gap_n": int((part.external_role == "gap").sum()),
                    "query_n": len(qi),
                    "support_normal_n": int((ys == 0).sum()),
                    "support_fault_n": int((ys == 1).sum()),
                    "query_normal_n": int((yq == 0).sum()),
                    "query_fault_n": int((yq == 1).sum()),
                    "stage": stage,
                    "adapter_status": "|".join(adapter_status),
                    "calibration_policy": cfg.get("calibration_policy", "audit_only"),
                    "risk_coverage_macro_f1_auc": score,
                    **m, **ci,
                })

                reliability_table(yq, p).assign(
                    domain=domain, support_fraction=frac, stage=stage
                ).to_csv(rel_dir / f"reliability__{domain}__support{int(frac*100):02d}__{stage}.csv", index=False)

                if stage in stages_for_review:
                    rc.assign(domain=domain, support_fraction=frac, stage=stage).to_csv(
                        rc_dir / f"risk_coverage__{domain}__support{int(frac*100):02d}__{stage}.csv", index=False
                    )
                    for rb in cfg["review_budgets"]:
                        rr = apply_review_budget(yq, p, float(rb))
                        review_rows.append({
                            "domain": domain,
                            "support_fraction": frac,
                            "support_fraction_actual": actual_frac,
                            "support_n": len(si),
                            "query_n": len(qi),
                            "stage": stage,
                            "review_budget": rb,
                            **rr,
                        })

            pred = qry.copy().reset_index(drop=True)
            pred["global_index"] = qi; pred["y_true"] = yq
            pred["p_source_ensemble"] = p_source
            pred["p_adapter"] = p_adapter
            pred["p_smoothed"] = p_smooth
            pred.to_csv(pred_dir / f"prediction_trace__{domain}__support{int(frac*100):02d}.csv", index=False)

    df = pd.DataFrame(all_rows)
    df.to_csv(out / "support_fraction_and_ablation_results.csv", index=False)
    rdf = pd.DataFrame(review_rows)
    rdf.to_csv(out / "fixed_review_budget_results.csv", index=False)

    # A compact manuscript-facing table uses only the predeclared primary support
    # fraction and the primary review stage; no best-on-query operating point is chosen.
    primary = float(cfg["primary_support_fraction"])
    primary_stage = cfg.get("primary_review_stage", "plus_temporal_median")
    mtab = df[(df.support_fraction == primary)].copy()
    mtab.to_csv(out / "PRIMARY_support_ablation_table.csv", index=False)
    rtab = rdf[(rdf.support_fraction == primary) & (rdf.stage == primary_stage)].copy()
    rtab.to_csv(out / "PRIMARY_fixed_review_budget_table.csv", index=False)

    print(df[["domain", "support_fraction", "stage", "macro_f1", "normal_f1", "fault_f1", "ece", "brier"]].to_string(index=False))
    print("SUPPORT / ABLATION RUN COMPLETE")


if __name__ == "__main__":
    main()
