"""Train the linear SVM readout for E0, E1 and E2 and evaluate E0 by recording.
Inputs: Cached liquid states, labels, record IDs and partition metadata.
Outputs: <work-dir>/results: NPZ predictions, all_runs.csv and E4_per_record.csv.
"""

import os
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split, StratifiedGroupKFold

DATA_DIR  = "ExpIntraInter/data"
STATE_DIR = "ExpIntraInter/states"
OUT_DIR   = "ExpIntraInter/results"

LIQUID_SEEDS   = [11, 23, 42, 77, 101]
INTRA_SPLIT_SEEDS = [7, 42, 123, 999, 2026]
LEAK_FRACTIONS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0]
CV_REPEATS, CV_FOLDS = 3, 4

LOAD_IN_RAM = True


ALPHA, EPOCHS, BATCH, GAMMA_W, RND = 1e-4, 15, 4096, 0.6, 2026
CLASSES = np.array([0, 1, 2])
CLASS_NAMES = ["N", "SVEB", "VEB"]


def fit_predict(X, y, tr_idx, te_idx, seed=RND):


    n_f = X.shape[1]
    s1 = np.zeros(n_f, dtype=np.float64)
    s2 = np.zeros(n_f, dtype=np.float64)
    for i in range(0, len(tr_idx), BATCH):
        xb = np.asarray(X[tr_idx[i:i + BATCH]], dtype=np.float64)
        s1 += xb.sum(axis=0)
        s2 += (xb ** 2).sum(axis=0)
    n = len(tr_idx)
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0.0)) + 1e-8
    mu = mu.astype(np.float32); sd = sd.astype(np.float32)

    ytr = y[tr_idx]
    base = compute_class_weight("balanced", classes=CLASSES, y=ytr)
    cw = {int(c): float(w) for c, w in zip(CLASSES, base ** GAMMA_W)}

    sgd = SGDClassifier(loss="hinge", penalty="l2", alpha=ALPHA,
                        fit_intercept=True, learning_rate="optimal",
                        max_iter=1, tol=None, class_weight=cw,
                        average=True, random_state=seed)

    rng = np.random.default_rng(seed)
    first = True
    for _ in range(EPOCHS):
        perm = rng.permutation(len(tr_idx))
        for i in range(0, len(perm), BATCH):
            sel = tr_idx[perm[i:i + BATCH]]
            xb = (np.asarray(X[sel], dtype=np.float32) - mu) / sd
            if first:
                sgd.partial_fit(xb, y[sel], classes=CLASSES)
                first = False
            else:
                sgd.partial_fit(xb, y[sel])

    preds = np.empty(len(te_idx), dtype=np.int64)
    for i in range(0, len(te_idx), BATCH):
        sel = te_idx[i:i + BATCH]
        xb = (np.asarray(X[sel], dtype=np.float32) - mu) / sd
        preds[i:i + len(sel)] = sgd.predict(xb)
    return preds


def cm3(yt, yp):
    return np.bincount(yt * 3 + yp, minlength=9).reshape(3, 3).astype(float)


def metrics(yt, yp):
    cm = cm3(yt, yp)
    n = cm.sum()
    tp = np.diag(cm)
    sup, pred = cm.sum(1), cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(3), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(3), where=sup > 0)
    tn, fp = n - sup - pred + tp, pred - tp
    spec = np.divide(tn, tn + fp, out=np.zeros(3), where=(tn + fp) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3),
                   where=(prec + rec) > 0)
    num = tp.sum() * n - (sup * pred).sum()
    den = (np.sqrt(max(n * n - (pred ** 2).sum(), 0)) *
           np.sqrt(max(n * n - (sup ** 2).sum(), 0)))
    out = dict(accuracy=tp.sum() / n, balanced_accuracy=rec.mean(),
               macro_precision=prec.mean(), macro_sensitivity=rec.mean(),
               macro_specificity=spec.mean(), macro_f1=f1.mean(),
               weighted_f1=float((f1 * sup).sum() / n),
               mcc=(num / den if den > 0 else 0.0), n_test=int(n))
    for i, c in enumerate(CLASS_NAMES):
        out[f"Se_{c}"] = rec[i]; out[f"P_{c}"] = prec[i]
        out[f"Sp_{c}"] = spec[i]; out[f"F1_{c}"] = f1[i]
    return out


def save_run(tag, yt, yp, pat, rows, extra):
    np.savez_compressed(os.path.join(OUT_DIR, "preds", f"{tag}.npz"),
                        y_true=yt, y_pred=yp, patient=pat)
    rows.append(dict(run=tag, **extra, **metrics(yt, yp)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("ExpIntraInter"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=LIQUID_SEEDS, default=LIQUID_SEEDS)
    parser.add_argument("--memory-map", action="store_true", help="Read cached states without copying the entire matrix to RAM.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique.")
    LIQUID_SEEDS = args.seeds
    DATA_DIR = args.work_dir / "data"
    STATE_DIR = args.work_dir / "states"
    OUT_DIR = args.work_dir / "results"
    LOAD_IN_RAM = not args.memory_map
    os.makedirs(os.path.join(OUT_DIR, "preds"), exist_ok=True)

    with open(os.path.join(DATA_DIR, "meta.json")) as file:
        meta = json.load(file)
    N = meta["N"]
    y = np.load(os.path.join(DATA_DIR, "y_all.npy")).astype(np.int64)
    record_ids = np.load(os.path.join(DATA_DIR, "patient_all.npy"))
    DS1, DS2 = meta["DS1"], meta["DS2"]

    in_ds1 = np.isin(record_ids, DS1)
    in_ds2 = np.isin(record_ids, DS2)
    idx_ds1 = np.where(in_ds1)[0]
    idx_ds2 = np.where(in_ds2)[0]
    all_idx = np.arange(N)

    F = 343 * ((650 - 20) // 20 + 1)
    expected_bytes = N * F * np.dtype(np.float16).itemsize
    for seed in LIQUID_SEEDS:
        path = STATE_DIR / f"states_seed{seed}.dat"
        if not path.is_file() or path.stat().st_size != expected_bytes:
            parser.error(f"Missing or incorrectly sized state matrix: {path}")
    rows = []

    for lseed in LIQUID_SEEDS:
        spath = os.path.join(STATE_DIR, f"states_seed{lseed}.dat")
        Xmm = np.memmap(spath, mode="r", dtype=np.float16, shape=(N, F))
        print(f"\n================  liquid seed {lseed}  ================")
        if LOAD_IN_RAM:
            print(f" loading states into RAM ({N * F * 2 / 1e9:.2f} GB)...")
            X = np.array(Xmm)
            del Xmm
        else:
            X = Xmm


        print(" E0 inter (DS1 -> DS2)")
        yp = fit_predict(X, y, idx_ds1, idx_ds2)
        save_run(f"E0_inter_L{lseed}", y[idx_ds2], yp, record_ids[idx_ds2], rows,
                 dict(exp="E0", protocol="inter", liquid_seed=lseed,
                      split_seed="fixed", leak=0.0, fold=-1))


        for sseed in INTRA_SPLIT_SEEDS:
            tr, te = train_test_split(all_idx, test_size=0.5, shuffle=True,
                                      random_state=sseed, stratify=y)
            yp = fit_predict(X, y, tr, te)
            save_run(f"E0_intra_L{lseed}_S{sseed}", y[te], yp, record_ids[te], rows,
                     dict(exp="E0", protocol="intra", liquid_seed=lseed,
                          split_seed=sseed, leak=1.0, fold=-1))
            print(f" E0 intra split={sseed}  macroF1={rows[-1]['macro_f1']:.4f}")


        pool_leak, idx_eval = train_test_split(
            idx_ds2, test_size=0.5, shuffle=True, random_state=1234,
            stratify=y[idx_ds2])

        rng = np.random.default_rng(1234)
        for p in LEAK_FRACTIONS:
            if p == 0.0:
                add = np.array([], dtype=np.int64)
            elif p == 1.0:
                add = pool_leak
            else:


                keep = []
                for pid in DS2:
                    for c in CLASSES:
                        cand = pool_leak[(record_ids[pool_leak] == pid) &
                                         (y[pool_leak] == c)]
                        if len(cand) == 0:
                            continue
                        k = max(1, int(round(p * len(cand))))
                        keep.append(rng.choice(cand, size=k, replace=False))
                add = np.concatenate(keep) if keep else np.array([], dtype=np.int64)

            tr = np.concatenate([idx_ds1, add])
            yp = fit_predict(X, y, tr, idx_eval)
            save_run(f"E1_leak{p:g}_L{lseed}", y[idx_eval], yp,
                     record_ids[idx_eval], rows,
                     dict(exp="E1", protocol="leak", liquid_seed=lseed,
                          split_seed="fixed", leak=p, fold=-1,
                          n_leaked=int(len(add))))
            print(f" E1 p={p:<6g} n_leaked={len(add):6d} "
                  f"macroF1={rows[-1]['macro_f1']:.4f} "
                  f"F1_SVEB={rows[-1]['F1_SVEB']:.4f}")


        fold_id = 0
        for rep in range(CV_REPEATS):
            sgkf = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True,
                                        random_state=1000 + rep)
            for tr_f, te_f in sgkf.split(all_idx, y, groups=record_ids):
                rng_f = np.random.default_rng(5000 + fold_id)


                eval_f, sibling_pool_f = train_test_split(
                    te_f, test_size=0.5, shuffle=True,
                    random_state=5000 + fold_id, stratify=y[te_f])


                yp = fit_predict(X, y, tr_f, eval_f)
                save_run(f"E3_inter_L{lseed}_F{fold_id}", y[eval_f], yp,
                         record_ids[eval_f], rows,
                         dict(exp="E3", protocol="inter", liquid_seed=lseed,
                              split_seed="cv", leak=0.0, fold=fold_id,
                              n_train=len(tr_f)))
                mf_inter = rows[-1]["macro_f1"]


                n_fill = max(len(tr_f) - len(sibling_pool_f), 0)
                fill = rng_f.choice(tr_f, size=n_fill, replace=False)
                tr_i = np.concatenate([sibling_pool_f, fill])

                yp = fit_predict(X, y, tr_i, eval_f)
                save_run(f"E3_intra_L{lseed}_F{fold_id}", y[eval_f], yp,
                         record_ids[eval_f], rows,
                         dict(exp="E3", protocol="intra", liquid_seed=lseed,
                              split_seed="cv", leak=1.0, fold=fold_id,
                              n_train=len(tr_i),
                              n_siblings=len(sibling_pool_f)))
                print(f" E2 fold {fold_id:2d}  inter={mf_inter:.4f}  "
                      f"intra={rows[-1]['macro_f1']:.4f}  "
                      f"(siblings={len(sibling_pool_f)})")
                fold_id += 1

        del X
        import gc; gc.collect()


        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "all_runs.csv"),
                                  index=False)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "all_runs.csv"), index=False)


    per_rec = []
    for lseed in LIQUID_SEEDS:
        d = np.load(os.path.join(OUT_DIR, "preds", f"E0_inter_L{lseed}.npz"))
        yt, yp, pat = d["y_true"], d["y_pred"], d["patient"]
        for pid in DS2:
            m = pat == pid
            if m.sum() == 0:
                continue
            r = metrics(yt[m], yp[m])
            per_rec.append(dict(liquid_seed=lseed, record=pid,
                                n=int(m.sum()),
                                n_SVEB=int((yt[m] == 1).sum()),
                                n_VEB=int((yt[m] == 2).sum()),
                                **{k: r[k] for k in
                                   ["accuracy", "macro_f1", "Se_SVEB",
                                    "P_SVEB", "F1_SVEB", "Se_VEB", "F1_VEB"]}))
    pd.DataFrame(per_rec).to_csv(os.path.join(OUT_DIR, "E4_per_record.csv"),
                                 index=False)

    print(f"\nCompleted. Results saved in {OUT_DIR}")
