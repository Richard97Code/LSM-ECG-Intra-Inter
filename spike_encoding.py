"""Encode signals as spike trains and provide decoding utilities, including multi-threshold coding.
Inputs: Signal arrays, optional labels and encoding or decoding parameters.
Outputs: Spike arrays or memory-mapped files, labels when requested, and decoded signals.
"""

import os
import torch
import math
import numpy as np
from snntorch import spikegen
from scipy.ndimage import gaussian_filter1d


def TemporalRateCoding(data, labels, gain=1.0, offset=0, pop_size=1,
                       batch_size=1024, device=torch.device('cuda'),
                       out_dir=None, spike_filename='rate_spikes.dat',
                       labels_filename='labels.npy', save_to_disk=True):


    if not torch.is_tensor(data):
        x = torch.from_numpy(np.asarray(data)).to(device=device, dtype=torch.float32)
    else:
        x = data.to(device=device, dtype=torch.float32)


    if x.ndim == 2:
        x = x.unsqueeze(-1)
    elif x.ndim != 3:
        raise ValueError(f"Expected [N,L] or [N,L,C]; received {tuple(x.shape)}")

    N, L, C = x.shape


    if pop_size > 1:
        x = x.repeat(1, 1, pop_size)
    C_out = x.shape[-1]


    if save_to_disk:
        if out_dir is None:
            raise ValueError("out_dir is required when save_to_disk=True.")
        os.makedirs(out_dir, exist_ok=True)
        spikes_path = os.path.join(out_dir, spike_filename)
        labels_path = os.path.join(out_dir, labels_filename)
        np.save(labels_path, np.asarray(labels, dtype=np.int64))
        spikes_out = np.memmap(spikes_path, mode='w+', shape=(N, L, C_out), dtype=np.uint8)
    else:

        spikes_out = np.empty((N, L, C_out), dtype=np.uint8)


    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            batch = x[i:j]


            batch_tf = batch.permute(1, 0, 2).contiguous()


            spikes_tf = spikegen.rate(batch_tf, gain=gain, offset=offset, time_var_input=True)


            spikes_nb = spikes_tf.permute(1, 0, 2).contiguous().cpu().numpy().astype(np.uint8)

            spikes_out[i:j, :, :] = spikes_nb

            del batch, batch_tf, spikes_tf, spikes_nb
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    if isinstance(spikes_out, np.memmap):
        spikes_out.flush()

    return spikes_out


def Decode_TRateC(spikes, fs=360, gain=1, offset=0, tau_ms=12.0, kind="gauss"):


    s = np.asarray(spikes, dtype=np.float32)
    if s.ndim == 1: s = s[:, None]
    r = s.mean(axis=1)

    tau = tau_ms / 1000.0
    if kind == "exp":

        rad = int(np.ceil(5 * tau * fs))
        n = np.arange(-rad, rad+1, dtype=np.float32)
        h = np.exp(-np.abs(n) / (tau * fs))

    elif kind == "gauss":

        sigma = tau * fs
        rad = int(np.ceil(4 * sigma))
        n = np.arange(-rad, rad+1, dtype=np.float32)
        h = np.exp(-0.5 * (n / max(sigma, 1e-6))**2)
    else:
        raise ValueError("kind must be 'exp' or 'gauss'")
    h /= h.sum()

    p_hat = np.convolve(r, h, mode="same")
    x_hat = np.clip((p_hat - offset) / max(gain, 1e-8), 0.0, 1.0)
    return x_hat


def suggest_bin_pop(counts_train, dmax=None, perc=99.9, margin=1,
                    by_per_beat=False, batch_size=512):


    N, L_out, C = counts_train.shape
    global_max = 0

    if by_per_beat:

        per_beat_max = []
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            block = np.asarray(counts_train[i:j])
            block_max_per_beat = block.reshape(block.shape[0], -1).max(axis=1)
            per_beat_max.append(block_max_per_beat)
            global_max = max(global_max, int(block.max()))
        per_beat_max = np.concatenate(per_beat_max)
        k_p = float(np.percentile(per_beat_max, perc))
    else:


        dtype = counts_train.dtype
        max_value = 255 if dtype == np.uint8 else 65535
        hist = np.zeros(max_value + 1, dtype=np.int64)
        total = 0

        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            block = np.asarray(counts_train[i:j])
            vals, freqs = np.unique(block, return_counts=True)
            hist[vals] += freqs
            total += block.size
            global_max = max(global_max, int(block.max()))


        cutoff = (perc / 100.0) * total
        cum = 0
        k_p = 0
        for v, cnt in enumerate(hist):
            cum += cnt
            if cum >= cutoff:
                k_p = float(v)
                break


    k_p = math.ceil(k_p)
    bin_pop = k_p + margin


    if dmax is not None:
        bin_pop = min(bin_pop, int(dmax) + 1)


    bin_pop = max(bin_pop, 1)

    return {
        "k_percentile": k_p,
        "global_max": int(global_max),
        "percentile_used": perc,
        "margin": margin,
        "dmax": dmax,
        "bin_pop_suggested": int(bin_pop)
    }

def BoundedDelayLatencyCoding(data, Dmax=8, pop_size=1, batch_size=1024,
                              device=torch.device('cuda'),
                              dtype_counts=np.uint16):


    x = torch.as_tensor(np.asarray(data), dtype=torch.float32, device=device)
    if x.ndim == 2:
        x = x.unsqueeze(-1)
    elif x.ndim != 3:
        raise ValueError(f"Expected [N,L] or [N,L,C], received {tuple(x.shape)}")

    N, L, C = x.shape
    if pop_size > 1:
        x = x.repeat(1, 1, pop_size)
    C_out = x.shape[-1]
    L_out = L + Dmax

    counts = np.zeros((N, L_out, C_out), dtype=dtype_counts)

    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            xb = x[i:j].cpu().numpy()
            n_b = xb.shape[0]


            d   = np.floor(Dmax * (1.0 - xb)).astype(np.int32)
            t_i = np.arange(L, dtype=np.int32)[None, :, None]
            tp  = t_i + d


            for n in range(n_b):
                for c_idx in range(C_out):
                    tprime = tp[n, :, c_idx]
                    np.add.at(counts[i:j, :, c_idx], (n, tprime), 1)

    return counts

def counts_to_binary_population(mm_counts, bin_pop=16,
                                out_dir='outputs/latency_binarypop',
                                spike_filename='latency_spikes_bin.dat'):


    os.makedirs(out_dir, exist_ok=True)
    N, L_out, C = mm_counts.shape
    C_bin = C * bin_pop

    out_path = os.path.join(out_dir, spike_filename)
    mm_bin = np.memmap(out_path, mode='w+', shape=(N, L_out, C_bin), dtype=np.uint8)


    idx = np.arange(bin_pop, dtype=np.int32)

    for n in range(N):

        counts_n = np.asarray(mm_counts[n], dtype=np.int32)

        counts_n = np.clip(counts_n, 0, bin_pop)


        mask = (idx[None, None, :] < counts_n[..., None]).astype(np.uint8)


        mask_flat = mask.reshape(L_out, C_bin)
        mm_bin[n, :, :] = mask_flat

    mm_bin.flush()
    return mm_bin

def counts_to_binary_population_roundrobin(counts, labels=None, bin_pop=10,
                                           out_dir=None, spike_filename='latency_binary.dat',
                                           labels_filename='labels.npy', save_to_disk=True):
    counts = np.asarray(counts)
    if counts.ndim != 3:
        raise ValueError("counts must have shape [N, L_out, C]")

    N, L_out, C = counts.shape
    C_final = C * bin_pop
    spikes_bin = np.zeros((N, L_out, C_final), dtype=np.uint8)

    ptr = np.zeros((N, C), dtype=np.int32)

    for n in range(N):
        for c_idx in range(C):
            p = ptr[n, c_idx]
            base = c_idx * bin_pop
            for t in range(L_out):
                k = int(counts[n, t, c_idx])
                if k <= 0:
                    continue
                k_eff = min(k, bin_pop)
                idx = (p + np.arange(k_eff)) % bin_pop
                spikes_bin[n, t, base + idx] = 1
                p = (p + k) % bin_pop
            ptr[n, c_idx] = p

    if save_to_disk:
        if out_dir is None:
            raise ValueError("out_dir is required when save_to_disk=True.")
        os.makedirs(out_dir, exist_ok=True)
        bin_path = os.path.join(out_dir, spike_filename)
        mm = np.memmap(bin_path, mode='w+', dtype=np.uint8, shape=spikes_bin.shape)
        mm[:] = spikes_bin
        mm.flush()
        if labels is not None:
            np.save(os.path.join(out_dir, labels_filename), np.asarray(labels, dtype=np.int64))

    return spikes_bin

def binary_population_to_counts(spikes_bin, bin_pop):


    N, L_out, Ctot = spikes_bin.shape
    assert Ctot % bin_pop == 0, "Ctot must be a multiple of bin_pop"
    C_base = Ctot // bin_pop

    return spikes_bin.reshape(N, L_out, C_base, bin_pop).sum(axis=3).astype(np.uint16)


def decode_latency_dr_count(spikes_LC, Dmax, reduce="mean"):


    s = np.asarray(spikes_LC, dtype=np.uint16)
    if s.ndim == 1: s = s[:, None]
    L_out, C = s.shape
    L = L_out - Dmax

    x_hat_c = np.zeros((L, C), dtype=np.float32)
    for c in range(C):
        counts = s[:, c].copy()

        times = np.repeat(np.arange(L_out, dtype=np.int32), counts)
        ptr = 0
        for t in range(L):

            while ptr < len(times) and times[ptr] < t:
                ptr += 1
            if ptr >= len(times):
                d = Dmax
            else:
                tprime = times[ptr]
                if tprime > t + Dmax:
                    d = Dmax
                else:
                    d = tprime - t
                    ptr += 1
            x_hat_c[t, c] = 1.0 - d / max(Dmax, 1e-8)

    if reduce == "mean":
        return x_hat_c.mean(axis=1)
    elif reduce == "none":
        return x_hat_c
    else:
        raise ValueError("reduce must be 'mean' or 'none'")

def reconstruct_from_binary_rr(spikes_bin, bin_pop, Dmax, reduce="mean"):


    counts = binary_population_to_counts(spikes_bin, bin_pop)
    N, L_out, Cb = counts.shape
    L = L_out - Dmax
    xhat = np.zeros((N, L), dtype=np.float32)
    for n in range(N):
        xhat[n] = decode_latency_dr_count(counts[n], Dmax=Dmax, reduce=reduce)
    return xhat, counts


def MultiThreshold(data, labels, num_levels, detect_edges='both', include_endpoints=True,
                   separate_polarity=False, chunk_size=5000, out_dir=None,
                   spike_filename='spikes.dat', labels_filename='labels.npy', save_to_disk=True):


    data = np.asarray(data)
    assert data.ndim == 2, "data must have shape [N, T]"
    N, T = data.shape


    if include_endpoints:
        thresholds = np.linspace(0.0, 1.0, num_levels, dtype=data.dtype)
    else:
        thresholds = np.linspace(0.0, 1.0, num_levels + 2, dtype=data.dtype)[1:-1]


    K = len(thresholds)
    C_out = K if not separate_polarity else 2 * K


    if save_to_disk:
        if out_dir is None:
            raise ValueError("out_dir is required when save_to_disk=True.")
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, labels_filename), np.asarray(labels, dtype=np.int64))
        spikes_path = os.path.join(out_dir, spike_filename)
        spikes_out = np.memmap(spikes_path, mode='w+', dtype=np.uint8, shape=(N, T, C_out))
    else:
        spikes_out = np.zeros((N, T, C_out), dtype=np.uint8)


    thr_exp = thresholds[None, None, :]

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        sub = data[start:end]


        rises = (sub[:, 1:, None] >= thr_exp) & (sub[:, :-1, None] <  thr_exp)
        falls = (sub[:, 1:, None] <  thr_exp) & (sub[:, :-1, None] >= thr_exp)

        if separate_polarity:
            enc = np.zeros((end - start, T, 2 * K), dtype=np.uint8)
            if detect_edges in ('rising', 'both'):
                enc[:, 1:, :K] = rises
            if detect_edges in ('falling', 'both'):
                enc[:, 1:, K:] = falls
        else:
            enc = np.zeros((end - start, T, K), dtype=np.uint8)
            if detect_edges == 'rising':
                enc[:, 1:, :] = rises
            elif detect_edges == 'falling':
                enc[:, 1:, :] = falls
            elif detect_edges == 'both':
                enc[:, 1:, :] = rises | falls
            else:
                raise ValueError("detect_edges must be 'rising', 'falling' or 'both'.")

        spikes_out[start:end] = enc
        del sub, enc, rises, falls

    if isinstance(spikes_out, np.memmap):
        spikes_out.flush()

    return spikes_out, thresholds


def reconstruct_multithreshold(spikes, thresholds, separate_polarity=False,detect_edges='both',
                               init_mode='from_x0', x0=None, smooth_sigma=None):


    assert spikes.ndim == 3, "spikes must have shape [N, T, C_out]"
    N, T, C_out = spikes.shape
    thresholds = np.asarray(thresholds)
    K = len(thresholds)

    if separate_polarity:
        assert C_out == 2 * K, "With separate_polarity=True, expected C_out=2K"
        rises  = spikes[:, :, :K].astype(bool)
        falls  = spikes[:, :, K:].astype(bool)
    else:
        assert C_out == K, "With separate_polarity=False, expected C_out=K"
        events = spikes.astype(bool)


    H = np.zeros((N, T, K), dtype=np.uint8)


    if init_mode == 'from_x0':
        if x0 is None:
            raise ValueError("init_mode='from_x0' requires x0 [N].")
        x0 = np.asarray(x0).reshape(N, 1)
        H[:, 0, :] = (x0 >= thresholds[None, :]).astype(np.uint8)
    elif init_mode == 'zeros':
        H[:, 0, :] = 0
    elif init_mode == 'ones':
        H[:, 0, :] = 1
    else:
        raise ValueError("init_mode must be 'from_x0', 'zeros' or 'ones'.")


    if separate_polarity:

        for t in range(1, T):
            H[:, t, :] = H[:, t-1, :]
            if detect_edges in ('rising', 'both'):
                idx = rises[:, t, :]
                H[:, t, :][idx] = 1
            if detect_edges in ('falling', 'both'):
                idx = falls[:, t, :]
                H[:, t, :][idx] = 0
    else:


        if detect_edges == 'both':
            for t in range(1, T):
                H[:, t, :] = H[:, t-1, :]

                idx = events[:, t, :]
                H[:, t, :][idx] = 1 - H[:, t, :][idx]
        elif detect_edges == 'rising':
            for t in range(1, T):
                H[:, t, :] = H[:, t-1, :]
                idx = events[:, t, :]
                H[:, t, :][idx] = 1
        elif detect_edges == 'falling':
            for t in range(1, T):
                H[:, t, :] = H[:, t-1, :]
                idx = events[:, t, :]
                H[:, t, :][idx] = 0
        else:
            raise ValueError("detect_edges must be 'rising', 'falling' or 'both'.")


    x_hat = H.mean(axis=2).astype(np.float32)


    if smooth_sigma is not None and smooth_sigma > 0:
        for n in range(N):
            x_hat[n] = gaussian_filter1d(x_hat[n], sigma=smooth_sigma, mode='reflect')

    return x_hat
