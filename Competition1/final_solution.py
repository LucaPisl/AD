"""Reproducible solution for Competition 1.

Generates the three final submission files from data/data.csv:
  - sub12_joint_svdd_ensemble.csv (5-fold 130-model core)
  - sub13_ensemble_270m.csv       (270-model blend, w=0.60 on 10-fold)
  - sub16_balanced_270m_w42.csv   (270-model blend, w=0.42 on 10-fold)
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import FastICA
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent

ICA_FIT_ROWS = 100_000
MI_SAMPLE = 50_000
MI_THRESHOLD = 0.015
LR = 1e-3
WEIGHT_DECAY = 1e-3
WIDTHS_WIDE = (384, 256, 256, 128, 32)
WIDTHS_NARROW = (256, 256, 256, 128, 32)

SVDD_5F_SPEC = [
    (WIDTHS_NARROW, 0.990, 1024, 60, 5),
    (WIDTHS_WIDE, 0.992, 2048, 80, 5),
]
JOINT_5F_LAM05_SEEDS = 6
JOINT_5F_V2_SPEC = [(0.020, 5), (0.035, 5)]
VIEWA_10F_SPEC = [(1.5, 0.020, 4), (2.0, 0.020, 4)]
VIEWB_10F_SEEDS = 6


def load_data(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)
        assert headers[0] == "id", f"Unexpected first column: {headers[0]}"
        ids: list[str] = []
        rows: list[list[float]] = []
        for row in reader:
            if not row:
                continue
            ids.append(row[0].strip())
            rows.append([float(v) for v in row[1:]])
    return ids, np.asarray(rows, dtype=np.float64)


def to_unit_rank(raw_scores: np.ndarray) -> np.ndarray:
    return rankdata(raw_scores, method="average") / (len(raw_scores) + 1.0)


def fold_iqr_norm(log_scores: np.ndarray) -> np.ndarray:
    med = float(np.median(log_scores))
    iqr = float(np.percentile(log_scores, 75) - np.percentile(log_scores, 25)) + 1e-8
    return (log_scores - med) / iqr


def tail_scale(scores: np.ndarray) -> np.ndarray:
    med = float(np.median(scores))
    scale = float(np.percentile(scores, 99.8)) - med + 1e-8
    return (scores - med) / scale


def save_and_verify_submission(
    ids: list[str],
    scores: np.ndarray,
    out_path: Path,
    sample_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "score"])
        for row_id, sc in zip(ids, scores):
            writer.writerow([row_id, f"{sc:.8f}"])

    with out_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        out_rows = list(reader)

    with sample_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        sample_header = next(reader)
        sample_ids = [r[0].strip() for r in reader if r]

    assert header == ["id", "score"] == sample_header, f"Bad header: {header}"
    assert len(out_rows) == len(sample_ids), f"Row count mismatch: {len(out_rows)} vs {len(sample_ids)}"

    out_ids = [r[0] for r in out_rows]
    out_vals = np.array([float(r[1]) for r in out_rows], dtype=np.float64)

    assert out_ids == sample_ids, "IDs do not match sample_submission.csv order"
    assert len(set(out_ids)) == len(out_ids), "Duplicate IDs found"
    assert np.isfinite(out_vals).all(), "Found NaN or Inf in scores"
    assert (out_vals >= 0.0).all() and (out_vals <= 1.0).all(), "Scores outside [0, 1]"
    assert out_vals.std() > 0.01, "Scores look constant"

    print(
        f"Saved {out_path.name}: {len(out_rows):,} rows | "
        f"min={out_vals.min():.8f}, med={np.median(out_vals):.6f}, max={out_vals.max():.8f}",
        flush=True,
    )


def select_signal_ics(S_tr: np.ndarray, seed: int) -> np.ndarray:
    # Drop independent noise components whose max pairwise MI stays below threshold
    rng = np.random.RandomState(seed)
    m = min(MI_SAMPLE, len(S_tr))
    idx = rng.choice(len(S_tr), m, replace=False)
    Ss = S_tr[idx]
    d = Ss.shape[1]

    bins = np.empty_like(Ss, dtype=np.int32)
    for j in range(d):
        edges = np.quantile(Ss[:, j], np.linspace(0.0, 1.0, 21))
        edges[0] -= 1.0
        edges[-1] += 1.0
        bins[:, j] = np.digitize(Ss[:, j], edges[1:-1])

    mi_mat = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(i + 1, d):
            v = mutual_info_score(bins[:, i], bins[:, j])
            mi_mat[i, j] = v
            mi_mat[j, i] = v

    return np.where(mi_mat.max(axis=1) > MI_THRESHOLD)[0]


def build_encoder(d_in: int, widths: tuple[int, ...] = WIDTHS_WIDE) -> nn.Module:
    # Bias-free encoder avoids trivial hypersphere collapse in DeepSVDD
    layers: list[nn.Module] = []
    prev = d_in
    for i, w in enumerate(widths):
        layers.append(nn.Linear(prev, w, bias=False))
        if i < len(widths) - 1:
            layers.append(nn.LeakyReLU(0.1))
        prev = w
    return nn.Sequential(*layers)


def build_decoder(d_out: int, latent: int = WIDTHS_WIDE[-1]) -> nn.Module:
    return nn.Sequential(
        nn.Linear(latent, 128),
        nn.LeakyReLU(0.1),
        nn.Linear(128, 256),
        nn.LeakyReLU(0.1),
        nn.Linear(256, d_out),
    )


def train_and_score_model(
    X_tr: np.ndarray,
    X_eval: np.ndarray,
    seed: int,
    device: torch.device,
    widths: tuple[int, ...],
    trim_keep: float,
    batch_size: int,
    epochs: int,
    ae_lambda: float = 0.0,
    huber_delta: float = 1.0,
    clean_mask: np.ndarray | None = None,
    drop_last: bool = False,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)

    d = X_tr.shape[1]
    enc = build_encoder(d, widths).to(device)
    dec = build_decoder(d, widths[-1]).to(device) if ae_lambda > 0.0 else None
    params = list(enc.parameters()) + (list(dec.parameters()) if dec is not None else [])

    xt = torch.tensor(X_tr, dtype=torch.float32, device=device)
    mt = torch.tensor(clean_mask, dtype=torch.bool, device=device) if clean_mask is not None else None
    n_tr = len(xt)

    enc.eval()
    with torch.no_grad():
        if mt is not None:
            c_idx = torch.where(mt)[0][: min(30_000, int(mt.sum().item()))]
            c = enc(xt[c_idx]).mean(dim=0)
        else:
            c = enc(xt[: min(30_000, n_tr)]).mean(dim=0)
        eps = 0.05
        c[(c.abs() < eps) & (c < 0)] = -eps
        c[(c.abs() < eps) & (c >= 0)] = eps

    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=LR * 0.05)

    enc.train()
    if dec is not None:
        dec.train()

    batch_stop = n_tr - batch_size + 1 if drop_last else n_tr
    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, batch_stop, batch_size):
            idx_b = perm[s : s + batch_size]
            b = xt[idx_b]
            z = enc(b)
            dist2 = ((z - c) ** 2).sum(dim=1)
            if mt is not None:
                d_clean = dist2[mt[idx_b]]
                if len(d_clean) < 16:
                    continue
                k = max(1, int(trim_keep * len(d_clean)))
                svdd_loss = torch.topk(d_clean, k, largest=False).values.mean()
            else:
                k = max(1, int(trim_keep * len(dist2)))
                svdd_loss = torch.topk(dist2, k, largest=False).values.mean()

            if dec is not None:
                rec_loss = nn.functional.huber_loss(dec(z), b, delta=huber_delta)
                loss = svdd_loss + ae_lambda * rec_loss
            else:
                loss = svdd_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

    enc.eval()
    with torch.no_grad():
        tr_d2 = ((enc(xt[: min(40_000, n_tr)]) - c) ** 2).sum(dim=1).cpu().numpy()
        med_tr = float(np.median(tr_d2)) + 1e-12
        out = np.empty(len(X_eval), dtype=np.float64)
        for s in range(0, len(X_eval), 4096):
            e = min(s + 4096, len(X_eval))
            xb = torch.tensor(X_eval[s:e], dtype=torch.float32, device=device)
            out[s:e] = ((enc(xb) - c) ** 2).sum(dim=1).cpu().numpy() / med_tr

    del xt, mt, enc, dec
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_5fold_components(
    X: np.ndarray,
    device: torch.device,
    cache_dir: Path,
) -> dict[str, np.ndarray]:
    p8 = cache_dir / "oof_step8_ica_deepsvdd_deep5.npz"
    p10 = cache_dir / "oof_step10_joint_ae_svdd.npz"
    p12 = cache_dir / "oof_step12_joint_ae_svdd_v2.npz"

    if p8.exists() and p10.exists() and p12.exists():
        print(f"Loaded cached 5-fold OOF arrays from {cache_dir}", flush=True)
        d10 = np.load(p10)
        return {
            "d8_norm": np.load(p8)["oof_ar_norm"],
            "d10_ar_norm": d10["oof_ar_norm"],
            "d10_gm_raw": d10["oof_gm_raw"],
            "d12_norm": np.load(p12)["oof_ar_norm"],
        }

    n, d = X.shape
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    oof8_raw = np.empty(n, dtype=np.float64)
    oof8_norm = np.empty(n, dtype=np.float64)
    oof10_ar_raw = np.empty(n, dtype=np.float64)
    oof10_ar_norm = np.empty(n, dtype=np.float64)
    oof10_gm_raw = np.empty(n, dtype=np.float64)
    oof12_raw = np.empty(n, dtype=np.float64)
    oof12_norm = np.empty(n, dtype=np.float64)

    print("\nRunning 5-fold clean-IC models (130 models total)", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
        tf = time.time()
        f_seed = 42 + fold

        scaler = StandardScaler()
        X_tr_std = scaler.fit_transform(X[tr_idx])
        X_va_std = scaler.transform(X[va_idx])

        rng = np.random.RandomState(f_seed)
        ica_idx = rng.choice(len(X_tr_std), min(ICA_FIT_ROWS, len(X_tr_std)), replace=False)
        ica = FastICA(n_components=d, random_state=f_seed, max_iter=1000, tol=1e-4, whiten="unit-variance")
        ica.fit(X_tr_std[ica_idx])

        S_tr = ica.transform(X_tr_std)
        S_va = ica.transform(X_va_std)
        sig_idx = select_signal_ics(S_tr, seed=f_seed)
        S_tr_sig = S_tr[:, sig_idx].astype(np.float32)
        S_va_sig = S_va[:, sig_idx].astype(np.float32)

        # Pure 5-layer DeepSVDD (10 seeds/fold)
        sc8: list[np.ndarray] = []
        for r_idx, (widths, trim_k, bs, ep, n_s) in enumerate(SVDD_5F_SPEC):
            for s_idx in range(n_s):
                seed = 8000 + fold * 500 + r_idx * 100 + s_idx * 23
                sc8.append(
                    train_and_score_model(
                        S_tr_sig, S_va_sig, seed=seed, device=device,
                        widths=widths, trim_keep=trim_k, batch_size=bs, epochs=ep,
                        ae_lambda=0.0, drop_last=False,
                    )
                )
        va8_ar = np.mean(sc8, axis=0)
        oof8_raw[va_idx] = va8_ar
        oof8_norm[va_idx] = fold_iqr_norm(np.log1p(va8_ar))

        # Joint AE + DeepSVDD with lambda=0.05 (6 seeds/fold)
        sc10: list[np.ndarray] = []
        for s_idx in range(JOINT_5F_LAM05_SEEDS):
            seed = 15000 + fold * 200 + s_idx * 29
            sc10.append(
                train_and_score_model(
                    S_tr_sig, S_va_sig, seed=seed, device=device,
                    widths=WIDTHS_WIDE, trim_keep=0.990, batch_size=2048, epochs=75,
                    ae_lambda=0.05, huber_delta=1.0, drop_last=False,
                )
            )
        va10_ar = np.mean(sc10, axis=0)
        va10_gm = np.mean([np.log1p(v) for v in sc10], axis=0)
        oof10_ar_raw[va_idx] = va10_ar
        oof10_ar_norm[va_idx] = fold_iqr_norm(np.log1p(va10_ar))
        oof10_gm_raw[va_idx] = va10_gm

        # Joint AE + DeepSVDD with lambda=0.02 and 0.035 (10 seeds/fold)
        sc12: list[np.ndarray] = []
        for l_idx, (lam, n_s) in enumerate(JOINT_5F_V2_SPEC):
            for s_idx in range(n_s):
                seed = 22000 + fold * 500 + l_idx * 100 + s_idx * 31
                sc12.append(
                    train_and_score_model(
                        S_tr_sig, S_va_sig, seed=seed, device=device,
                        widths=WIDTHS_WIDE, trim_keep=0.990, batch_size=2048, epochs=80,
                        ae_lambda=lam, huber_delta=1.0, drop_last=False,
                    )
                )
        va12_ar = np.mean(sc12, axis=0)
        oof12_raw[va_idx] = va12_ar
        oof12_norm[va_idx] = fold_iqr_norm(np.log1p(va12_ar))

        print(f"  5-fold {fold}/4 done in {time.time() - tf:5.1f}s | sig_ICs={len(sig_idx):2d}/{d}", flush=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p8, oof_ar_raw=oof8_raw, oof_ar_norm=oof8_norm)
    np.savez_compressed(p10, oof_ar_raw=oof10_ar_raw, oof_ar_norm=oof10_ar_norm, oof_gm_raw=oof10_gm_raw)
    np.savez_compressed(p12, oof_ar_raw=oof12_raw, oof_ar_norm=oof12_norm)

    print(
        f"5-fold OOF alignment Spearman: pure={spearmanr(oof8_raw, oof8_norm).statistic:.6f}, "
        f"lam05={spearmanr(oof10_ar_raw, oof10_ar_norm).statistic:.6f}, "
        f"lam02_035={spearmanr(oof12_raw, oof12_norm).statistic:.6f}",
        flush=True,
    )
    return {
        "d8_norm": oof8_norm,
        "d10_ar_norm": oof10_ar_norm,
        "d10_gm_raw": oof10_gm_raw,
        "d12_norm": oof12_norm,
    }


def run_10fold_components(
    X: np.ndarray,
    device: torch.device,
    cache_dir: Path,
) -> dict[str, np.ndarray]:
    p13 = cache_dir / "oof_step13_10f_v3.npz"
    if p13.exists():
        print(f"Loaded cached 10-fold OOF arrays from {p13}", flush=True)
        d13 = np.load(p13)
        return {"a13_norm": d13["oof_a_norm"], "b13_norm": d13["oof_b_norm"]}

    n, d = X.shape
    kf = KFold(n_splits=10, shuffle=True, random_state=1337)

    oof_a_gm = np.empty(n, dtype=np.float64)
    oof_a_norm = np.empty(n, dtype=np.float64)
    oof_b_gm = np.empty(n, dtype=np.float64)
    oof_b_norm = np.empty(n, dtype=np.float64)

    print("\nRunning 10-fold multi-view models (140 models total)", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
        tf = time.time()
        f_seed = 100 + fold

        scaler = StandardScaler()
        X_tr_std = scaler.fit_transform(X[tr_idx])
        X_va_std = scaler.transform(X[va_idx])

        rng = np.random.RandomState(f_seed)
        ica_idx = rng.choice(len(X_tr_std), min(ICA_FIT_ROWS, len(X_tr_std)), replace=False)
        ica = FastICA(n_components=d, random_state=f_seed, max_iter=2000, tol=2e-4, whiten="unit-variance")
        ica.fit(X_tr_std[ica_idx])
        if ica.n_iter_ >= 2000:
            ica = FastICA(n_components=d, random_state=f_seed + 500, max_iter=2000, tol=5e-4, whiten="unit-variance")
            ica.fit(X_tr_std[ica_idx])

        S_tr = ica.transform(X_tr_std).astype(np.float32)
        S_va = ica.transform(X_va_std).astype(np.float32)
        sig_idx = select_signal_ics(S_tr, seed=f_seed)
        S_tr_sig = S_tr[:, sig_idx]
        S_va_sig = S_va[:, sig_idx]

        # Internal 2-fold OOF pass on tr_idx to mask the top 1% most anomalous training rows
        kf_in = KFold(n_splits=2, shuffle=True, random_state=700 + fold)
        s1_oof = np.empty(len(S_tr_sig), dtype=np.float64)
        for fi, (ia, ib) in enumerate(kf_in.split(S_tr_sig)):
            s1_oof[ib] = train_and_score_model(
                S_tr_sig[ia], S_tr_sig[ib],
                seed=70000 + fold * 100 + fi * 17, device=device,
                widths=WIDTHS_WIDE, trim_keep=0.990, batch_size=2048, epochs=60,
                ae_lambda=0.020, huber_delta=1.5, clean_mask=None, drop_last=True,
            )
        clean_mask = s1_oof <= np.percentile(s1_oof, 99.0)

        # View A: 2-stage clean-IC models with Huber delta 1.5 and 2.0 (8 seeds/fold)
        sc_a: list[np.ndarray] = []
        for l_idx, (delta, lam, n_s) in enumerate(VIEWA_10F_SPEC):
            for s_idx in range(n_s):
                seed = 80000 + fold * 1000 + l_idx * 200 + s_idx * 37
                sc_a.append(
                    train_and_score_model(
                        S_tr_sig, S_va_sig, seed=seed, device=device,
                        widths=WIDTHS_WIDE, trim_keep=0.997, batch_size=2048, epochs=80,
                        ae_lambda=lam, huber_delta=delta, clean_mask=clean_mask, drop_last=True,
                    )
                )
        va_a_gm = np.mean([np.log1p(v) for v in sc_a], axis=0)
        oof_a_gm[va_idx] = va_a_gm
        oof_a_norm[va_idx] = fold_iqr_norm(va_a_gm)

        # View B: all-37-IC models with Huber delta 2.0 (6 seeds/fold)
        sc_b: list[np.ndarray] = []
        for s_idx in range(VIEWB_10F_SEEDS):
            seed = 90000 + fold * 1000 + s_idx * 43
            sc_b.append(
                train_and_score_model(
                    S_tr, S_va, seed=seed, device=device,
                    widths=WIDTHS_WIDE, trim_keep=0.990, batch_size=2048, epochs=80,
                    ae_lambda=0.030, huber_delta=2.0, clean_mask=None, drop_last=True,
                )
            )
        va_b_gm = np.mean([np.log1p(v) for v in sc_b], axis=0)
        oof_b_gm[va_idx] = va_b_gm
        oof_b_norm[va_idx] = fold_iqr_norm(va_b_gm)

        print(f"  10-fold {fold}/9 done in {time.time() - tf:5.1f}s | sig_ICs={len(sig_idx):2d}/{d}", flush=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p13, oof_a_gm=oof_a_gm, oof_a_norm=oof_a_norm, oof_b_gm=oof_b_gm, oof_b_norm=oof_b_norm)
    print(
        f"10-fold OOF alignment Spearman: viewA={spearmanr(oof_a_gm, oof_a_norm).statistic:.6f}, "
        f"viewB={spearmanr(oof_b_gm, oof_b_norm).statistic:.6f}",
        flush=True,
    )
    return {"a13_norm": oof_a_norm, "b13_norm": oof_b_norm}


def build_final_submissions(
    ids: list[str],
    c5: dict[str, np.ndarray],
    c10: dict[str, np.ndarray],
    out_dir: Path,
    sample_path: Path,
) -> None:
    t8 = tail_scale(c5["d8_norm"])
    t10_ar = tail_scale(c5["d10_ar_norm"])
    t10_gm = tail_scale(c5["d10_gm_raw"])
    t12 = tail_scale(c5["d12_norm"])
    ta13 = tail_scale(c10["a13_norm"])
    tb13 = tail_scale(c10["b13_norm"])

    blend_sub12 = 0.55 * t12 + 0.25 * t10_ar + 0.20 * t8
    save_and_verify_submission(ids, to_unit_rank(blend_sub12), out_dir / "sub12_joint_svdd_ensemble.csv", sample_path)

    blend_sub13 = 0.40 * ta13 + 0.20 * tb13 + 0.20 * t12 + 0.10 * t10_gm + 0.10 * t8
    save_and_verify_submission(ids, to_unit_rank(blend_sub13), out_dir / "sub13_ensemble_270m.csv", sample_path)

    blend_sub16 = 0.28 * ta13 + 0.14 * tb13 + 0.30 * t12 + 0.14 * t10_gm + 0.14 * t8
    save_and_verify_submission(ids, to_unit_rank(blend_sub16), out_dir / "sub16_balanced_270m_w42.csv", sample_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final Competition 1 submissions.")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data")
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR / "submissions")
    parser.add_argument("--cache-dir", type=Path, default=BASE_DIR / "cache")
    return parser.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    data_path = args.data_dir / "data.csv"
    sample_path = args.data_dir / "sample_submission.csv"

    ids, X = load_data(data_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loaded {len(ids):,} rows x {X.shape[1]} features in {time.time() - t0:.1f}s (device={device})", flush=True)

    c5 = run_5fold_components(X, device=device, cache_dir=args.cache_dir)
    c10 = run_10fold_components(X, device=device, cache_dir=args.cache_dir)
    build_final_submissions(ids, c5, c10, out_dir=args.out_dir, sample_path=sample_path)

    print(f"\nDone in {(time.time() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
