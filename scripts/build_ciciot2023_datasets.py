#!/usr/bin/env python3
"""
Data-preparation pipeline following Almahaqeri et al. (Sci Rep 2026), Algorithm 1, Phases I-IV.

  Phase I   Read every Merged*.csv, drop non-finite rows, count labels per file.
  Phase II  Stratified allocation  n_k = max(M_min, floor(n_k / N * N_target))   (Eq. 1)
  Phase III Draw the sample uniformly at random from ALL files (exact quotas via
            multivariate-hypergeometric split across files), for:
              - binary    : all benign + random attacks, 4M rows total
              - 34-class  : 5M rows, >= 1000 per class where available
              - 8-class   : the same 34-class rows, relabelled to the 8 attack families
  Phase IV  Stratified 80/20 split -> LightGBM gain importance on a 200k subset of the
            TRAIN part only -> keep features with gain > median -> StandardScaler fitted
            on TRAIN only (selected features).

Output, one folder per task (binary / multiclass8 / multiclass34):
    dataset.parquet        single merged file: all features + label + split (train/test)
    selected_features.json selected features + threshold
    feature_gain.csv       gain of every feature, sorted
    scaler.joblib          StandardScaler fitted on train[selected]
    label_map.json         label -> integer id
plus class_counts.csv and run_summary.json in the output root.

Works with whatever feature columns the files contain (39 or 46) and warns about any
official CICIoT2023 feature that is missing.

Example:
    python build_ciciot2023_datasets.py \
        --data-dir /home/dhanush2026/dhanush2026/AI_IDS_2/Dataset_ORG/MERGED_CSV/ \
        --out-dir  /home/dhanush2026/dhanush2026/AI_IDS_2/prepared
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

OFFICIAL = [
    "flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate", "Drate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count",
    "fin_count", "urg_count", "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH",
    "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG",
    "Std", "Tot size", "IAT", "Number", "Magnitue", "Radius", "Covariance", "Variance", "Weight",
]
ALIAS = {"time_to_live": "duration", "magnitude": "magnitue"}
WEB = {"sqlinjection", "commandinjection", "xss", "backdoor_malware",
       "uploading_attack", "browserhijacking"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def is_benign(label):
    return label.lower().startswith(("benign", "normal"))


def family(label):
    """34 fine labels -> 8 families (DDoS, DoS, Mirai, Recon, Spoofing, BruteForce, WebBased, Benign)."""
    l = label.lower()
    if is_benign(l):
        return "Benign"
    if l.startswith("ddos"):
        return "DDoS"
    if l.startswith("dos"):
        return "DoS"
    if l.startswith("mirai"):
        return "Mirai"
    if l.startswith("recon") or l.startswith("vulnerabilityscan"):
        return "Recon"
    if "spoof" in l:
        return "Spoofing"
    if "bruteforce" in l:
        return "BruteForce"
    if l in WEB:
        return "WebBased"
    raise ValueError(f"Cannot map label '{label}' to a family - edit family() in the script.")


def load_clean(path):
    """Read one file as float32, strip header names, drop non-finite rows."""
    raw = pd.read_csv(path, nrows=0).columns
    lab_raw = next(c for c in raw if c.strip().lower() == "label")
    df = pd.read_csv(path, dtype={c: "float32" for c in raw if c != lab_raw})
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={lab_raw.strip(): "label"})
    df["label"] = df["label"].astype(str).str.strip()
    feats = [c for c in df.columns if c != "label"]
    ok = np.isfinite(df[feats].to_numpy()).all(axis=1)
    dropped = int((~ok).sum())
    return df.loc[ok].reset_index(drop=True), feats, dropped


def select_features(X_train, y_train, feats, seed, subset=200_000):
    """LightGBM gain importance on a stratified subset of TRAIN; keep gain > median (Eq. 3-4)."""
    if len(X_train) > subset:
        X_sub, _, y_sub, _ = train_test_split(
            X_train, y_train, train_size=subset, stratify=y_train, random_state=seed)
    else:
        X_sub, y_sub = X_train, y_train
    clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=31,
                             class_weight="balanced", importance_type="gain",
                             random_state=seed, n_jobs=-1, verbose=-1)
    clf.fit(X_sub, y_sub)
    gain = clf.booster_.feature_importance(importance_type="gain")
    gdf = pd.DataFrame({"feature": feats, "gain": gain}).sort_values("gain", ascending=False)
    thr = float(np.median(gain))
    selected = [f for f, g in zip(feats, gain) if g > thr]
    return selected, thr, gdf.reset_index(drop=True)


def save_frame(df, path):
    try:
        df.to_parquet(path.with_suffix(".parquet"), index=False)
    except ImportError:
        log("pyarrow not installed - saving CSV instead")
        df.to_csv(path.with_suffix(".csv"), index=False)


def finish_task(name, ds, feats, args, out_root):
    """Split 80/20 (stratified), select features on train only, fit scaler on train only, save."""
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    classes = sorted(ds["label"].unique())
    label_map = {c: i for i, c in enumerate(classes)}
    y = ds["label"].map(label_map).to_numpy()

    idx_tr, idx_te = train_test_split(np.arange(len(ds)), test_size=0.2,
                                      stratify=y, random_state=args.seed)
    ds["split"] = "train"
    ds.loc[ds.index[idx_te], "split"] = "test"

    X_tr = ds.iloc[idx_tr][feats].to_numpy()
    selected, thr, gdf = select_features(X_tr, y[idx_tr], feats, args.seed)
    scaler = StandardScaler().fit(ds.iloc[idx_tr][selected])

    save_frame(ds, out / "dataset")
    gdf.to_csv(out / "feature_gain.csv", index=False)
    joblib.dump(scaler, out / "scaler.joblib")
    (out / "label_map.json").write_text(json.dumps(label_map, indent=2))
    (out / "selected_features.json").write_text(json.dumps(
        {"n_candidate": len(feats), "n_selected": len(selected),
         "median_gain_threshold": thr, "selected": selected}, indent=2))
    log(f"[{name}] rows={len(ds):,} classes={len(classes)} train={len(idx_tr):,} "
        f"test={len(idx_te):,} selected {len(selected)}/{len(feats)} features")
    return {"rows": len(ds), "classes": len(classes), "n_selected": len(selected),
            "selected": selected}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/dhanush2026/dhanush2026/AI_IDS_2/Dataset_ORG/MERGED_CSV/")
    ap.add_argument("--pattern", default="Merged*.csv",
                    help="Excludes Multiclass_IDS_Dataset.csv (a reduced 29-feature file)")
    ap.add_argument("--out-dir", default="./ciciot2023_prepared")
    ap.add_argument("--target-binary", type=int, default=4_000_000)
    ap.add_argument("--target-multi", type=int, default=5_000_000)
    ap.add_argument("--min-per-class", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-files", type=int, default=0, help="debug: only use the first N files")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    files = sorted(glob.glob(os.path.join(args.data_dir, args.pattern)))
    if args.max_files:
        files = files[:args.max_files]
    if not files:
        raise SystemExit("No files matched.")
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    log(f"{len(files)} files")

    # ---------------- Phase I: clean + count labels per file ----------------
    per_file, feats, dropped_total = [], None, 0
    for f in files:
        df, fe, dropped = load_clean(f)
        if feats is None:
            feats = fe
        elif fe != feats:
            raise SystemExit(f"Header mismatch in {f}")
        per_file.append(df["label"].value_counts())
        dropped_total += dropped
    mat = pd.DataFrame(per_file).fillna(0).astype(np.int64)          # files x classes
    classes = sorted(mat.columns)
    mat = mat[classes]
    tot = mat.sum()
    N = int(tot.sum())
    log(f"rows after cleaning: {N:,} (non-finite rows dropped: {dropped_total:,}); "
        f"{len(classes)} distinct labels; {len(feats)} features")
    if len(classes) != 34:
        log(f"WARNING: expected 34 fine-grained labels, found {len(classes)}")
    missing = [c for c in OFFICIAL if ALIAS.get(c.lower(), c.lower())
               not in {ALIAS.get(x.lower(), x.lower()) for x in feats}]
    if missing:
        log(f"WARNING: {len(missing)} official features absent from the files: {missing}")
    fam = {c: family(c) for c in classes}                              # fails early on unknown labels

    # ---------------- Phase II: allocation ----------------
    tgt34 = {k: int(min(tot[k], max(args.min_per_class,
                                    np.floor(tot[k] / N * args.target_multi)))) for k in classes}
    ben_cls = [k for k in classes if is_benign(k)]
    atk_cls = [k for k in classes if not is_benign(k)]
    n_ben = int(tot[ben_cls].sum())
    n_atk = int(tot[atk_cls].sum())
    atk_target = int(max(0, min(n_atk, args.target_binary - n_ben)))
    log(f"34-class sample total = {sum(tgt34.values()):,}; binary = {n_ben:,} benign + {atk_target:,} attack")

    # exact per-file quotas -> uniform random sample over the whole dataset
    q34 = np.zeros(mat.shape, dtype=np.int64)
    for j, k in enumerate(classes):
        if tgt34[k] > 0:
            q34[:, j] = rng.multivariate_hypergeometric(mat[k].to_numpy(), tgt34[k])
    atk_per_file = mat[atk_cls].sum(axis=1).to_numpy()
    q_atk = (rng.multivariate_hypergeometric(atk_per_file, atk_target)
             if atk_target > 0 else np.zeros(len(files), dtype=np.int64))

    # ---------------- Phase III: draw the samples ----------------
    pieces34, pieces_bin = [], []
    ben_set = set(ben_cls)
    for i, f in enumerate(files):
        df, _, _ = load_clean(f)
        lab = df["label"].to_numpy()
        take = []
        for j, k in enumerate(classes):
            if q34[i, j]:
                take.append(rng.choice(np.flatnonzero(lab == k), q34[i, j], replace=False))
        if take:
            pieces34.append(df.iloc[np.concatenate(take)])
        is_b = df["label"].isin(ben_set).to_numpy()
        take_b = [np.flatnonzero(is_b)]
        if q_atk[i]:
            take_b.append(rng.choice(np.flatnonzero(~is_b), q_atk[i], replace=False))
        pb = df.iloc[np.concatenate(take_b)].copy()
        pb["label"] = np.where(pb["label"].isin(ben_set), "Benign", "Attack")
        pieces_bin.append(pb)
        if (i + 1) % 10 == 0 or i + 1 == len(files):
            log(f"sampled {i + 1}/{len(files)} files")

    ds34 = pd.concat(pieces34, ignore_index=True).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    ds_bin = pd.concat(pieces_bin, ignore_index=True).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    ds8 = ds34.copy()
    ds8["label"] = ds8["label"].map(fam)
    del pieces34, pieces_bin

    cc = pd.DataFrame({"original": tot, "sampled_34class": pd.Series(tgt34), "family": pd.Series(fam)})
    cc.to_csv(out_root / "class_counts.csv")

    # ---------------- Phase IV: split, feature selection, scaler ----------------
    summary = {"files": len(files), "rows_after_cleaning": N, "features": feats,
               "missing_official_features": missing}
    summary["binary"] = finish_task("binary", ds_bin, feats, args, out_root)
    summary["multiclass34"] = finish_task("multiclass34", ds34, feats, args, out_root)
    summary["multiclass8"] = finish_task("multiclass8", ds8, feats, args, out_root)
    (out_root / "run_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"done -> {out_root.resolve()}")


if __name__ == "__main__":
    main()