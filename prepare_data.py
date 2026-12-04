"""Prepare and encode MIT-BIH heartbeats using median filtering and multi-threshold coding.
Inputs: Local MIT-BIH WFDB recordings and annotations (--mitdb-dir).
Outputs: <work-dir>/data: spike trains, class labels, record IDs, beat order and metadata.
"""

import os
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import resample
import wfdb

import signal_preprocessing as preprocessing
import spike_encoding as encoding


PATH_MITBIH = Path("data/mitdb")

OUT_DIR = Path("ExpIntraInter/data")

LEFT_SEC, RIGHT_SEC, TARGET_FS = 0.8, 0.8, 360
NUM_LEVELS = 200

NORMAL_BEATS = ['N', 'L', 'R', 'e', 'j']
SVEB_BEATS   = ['A', 'a', 'J', 'S']
VEB_BEATS    = ['V', 'E']
KEEP_BEATS   = NORMAL_BEATS + SVEB_BEATS + VEB_BEATS

DS1 = ['101', '106', '108', '109', '112', '114', '115', '116', '118', '119',
       '122', '124', '201', '203', '205', '207', '208', '209', '215', '220',
       '223', '230']
DS2 = ['100', '103', '105', '111', '113', '117', '121', '123', '200', '202',
       '210', '212', '213', '214', '219', '221', '222', '228', '231', '232',
       '233', '234']

SYM_TO_SUPER = {}
for s in NORMAL_BEATS: SYM_TO_SUPER[s] = 0
for s in SVEB_BEATS:   SYM_TO_SUPER[s] = 1
for s in VEB_BEATS:    SYM_TO_SUPER[s] = 2


def load_ecg(file, target_fs=360):
    record = wfdb.rdrecord(file)
    annotation = wfdb.rdann(file, 'atr')
    p_signal = record.p_signal[:, 0]
    fs_in = record.fs
    atr_sym = annotation.symbol
    atr_sample = annotation.sample

    if fs_in == target_fs:
        return p_signal, atr_sym, atr_sample, fs_in

    factor = target_fs / fs_in
    new_len = int(round(len(p_signal) * factor))
    sig_rs = resample(p_signal, new_len)
    samp_rs = np.clip(np.round(atr_sample * factor).astype(int), 0, new_len - 1)
    return sig_rs, atr_sym, samp_rs, target_fs


def segment_record(p_signal, df_ann, left_sec, right_sec, fs, record_id):

    left_samples = int(round(left_sec * fs))
    right_samples = int(round(right_sec * fs))
    num_cols = left_samples + 1 + right_samples

    X, y, pid, order = [], [], [], []
    for k, (samp, sym) in enumerate(zip(df_ann.atr_sample, df_ann.atr_sym)):
        a = samp - left_samples
        b = samp + right_samples + 1
        if a >= 0 and b <= len(p_signal):
            seg = p_signal[a:b]
            if len(seg) == num_cols:
                X.append(seg)
                y.append(SYM_TO_SUPER[sym])
                pid.append(record_id)
                order.append(k)
    return X, y, pid, order


def rowwise_minmax(X):


    X = np.asarray(X, dtype=np.float32)
    mn = X.min(axis=1, keepdims=True)
    mx = X.max(axis=1, keepdims=True)
    rng = mx - mn
    out = np.zeros_like(X)
    ok = (rng != 0).ravel()
    out[ok] = (X[ok] - mn[ok]) / rng[ok]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mitdb-dir", type=Path, default=PATH_MITBIH)
    parser.add_argument("--work-dir", type=Path, default=Path("ExpIntraInter"))
    args = parser.parse_args()
    OUT_DIR = args.work_dir / "data"
    records = DS1 + DS2
    missing = [str(args.mitdb_dir / f"{record}.{ext}") for record in records
               for ext in ("hea", "dat", "atr")
               if not (args.mitdb_dir / f"{record}.{ext}").is_file()]
    if missing:
        parser.error(f"Missing MIT-BIH files ({len(missing)}): {', '.join(missing[:5])}")
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Records to process: {len(records)}")

    X_list, y_list, pid_list, order_list = [], [], [], []

    for rec in records:
        p_signal, atr_sym, atr_sample, fs = load_ecg(str(args.mitdb_dir / rec),
                                                     target_fs=TARGET_FS)


        p_filt,_ = preprocessing.median_filters(p_signal, fs= fs, kernel_size_ms1= 200 , kernel_size_ms2= 600, mode='reflect')


        df_ann_all = pd.DataFrame({'atr_sym': atr_sym, 'atr_sample': atr_sample})
        df_ann = df_ann_all[df_ann_all.atr_sym.isin(KEEP_BEATS)].reset_index(drop=True)

        Xr, yr, pr, orr = segment_record(p_filt, df_ann, LEFT_SEC, RIGHT_SEC,
                                         fs, rec)
        X_list.extend(Xr); y_list.extend(yr)
        pid_list.extend(pr); order_list.extend(orr)
        print(f"  {rec}: {len(Xr):6d} heartbeats")

    X_all = np.vstack(X_list).astype(np.float32)
    y_all = np.asarray(y_list, dtype=np.int64)
    record_all = np.asarray(pid_list)
    order_all = np.asarray(order_list, dtype=np.int64)
    del X_list, y_list, pid_list, order_list

    N, T = X_all.shape
    print(f"\nTotal: {N} heartbeats of {T} samples")
    for c, name in enumerate(["N", "SVEB", "VEB"]):
        print(f"  {name:5s}: {(y_all == c).sum()}")


    print("\nNormalising (per-heartbeat min-max)...")
    X_all = rowwise_minmax(X_all)


    print(f"Encoding spike trains (K = {NUM_LEVELS})...")
    encoding.MultiThreshold(
        X_all, y_all,
        num_levels=NUM_LEVELS,
        detect_edges='both',
        include_endpoints=True,
        separate_polarity=False,
        chunk_size=5000,
        out_dir=OUT_DIR,
        spike_filename='spikes_all.dat',
        labels_filename='y_all.npy',
        save_to_disk=True)

    np.save(os.path.join(OUT_DIR, "patient_all.npy"), record_all)
    np.save(os.path.join(OUT_DIR, "order_all.npy"), order_all)

    meta = dict(N=int(N), T=int(T), C=int(NUM_LEVELS),
                DS1=DS1, DS2=DS2,
                counts={name: int((y_all == c).sum())
                        for c, name in enumerate(["N", "SVEB", "VEB"])},
                counts_DS1={name: int(((y_all == c) & np.isin(record_all, DS1)).sum())
                            for c, name in enumerate(["N", "SVEB", "VEB"])},
                counts_DS2={name: int(((y_all == c) & np.isin(record_all, DS2)).sum())
                            for c, name in enumerate(["N", "SVEB", "VEB"])})
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\nmeta.json:")
    print(json.dumps(meta["counts_DS1"], indent=2), "DS1")
    print(json.dumps(meta["counts_DS2"], indent=2), "DS2")
    print(f"\nCompleted. Files saved in {OUT_DIR}")
