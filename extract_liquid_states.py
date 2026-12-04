"""Simulate the fixed 3-D liquid state machine with snnTorch and extract windowed firing rates.
Inputs: Encoded spike trains and metadata from prepare_data.py; liquid seeds.
Outputs: <work-dir>/states: a state matrix per seed (float16 memmap with SAVE_TO_DISK=True).
"""

import os
import argparse
from pathlib import Path
import gc
import numpy as np
import torch
import torch.nn as nn
import snntorch as snn
from tqdm import tqdm

DATA_DIR = "ExpIntraInter/data"
STATE_DIR = "ExpIntraInter/states"


SEEDS = [11, 23, 42, 77, 101]

SAVE_TO_DISK = True


P_IN        = 0.1
BETA_E      = 0.95
BETA_I      = 0.80
U_THR       = 1.0
RHO         = 0.9
A_IN        = 0.05892
RESERVOIR   = (7, 7, 7)
EXCIT_RATIO = 0.8
DT          = 1.0
NUM_STEPS   = 650
C_VALS      = {"exc_exc": 0.3, "exc_inh": 0.2, "inh_exc": 0.4, "inh_inh": 0.1}
LAMBDA_VAL  = 0.8
MU_RSV      = np.array([0.020, 0.025, 0.050, 0.040])
G_REC       = 1.0
WIN, STRIDE = 20, 20
BATCH       = 2000


class LiquidStateMachine3D(nn.Module):


    def __init__(self, input_size, mu_in, seed, device):
        super().__init__()
        self.device = device
        self.input_size = input_size
        self.total_neurons = int(np.prod(RESERVOIR))
        self.dt = DT
        self.num_sim_steps = NUM_STEPS


        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        N = self.total_neurons


        self.input_rsv_connection = (
            torch.rand(input_size, N, device=device) < P_IN).float()
        cv = 1.0
        k = 1.0 / cv ** 2
        rate = mu_in / k
        W_in = torch.distributions.Gamma(concentration=k, rate=rate).sample(
            self.input_rsv_connection.shape).to(device)
        W_in = W_in * self.input_rsv_connection
        eps = 1e-8
        col_mean = (W_in.sum(dim=0, keepdim=True) /
                    (self.input_rsv_connection.sum(dim=0, keepdim=True) + eps))
        self.input_rsv_weights = (W_in * (mu_in / (col_mean + eps))).detach()


        n_exc = int(N * EXCIT_RATIO)
        types = np.array(['E'] * n_exc + ['I'] * (N - n_exc))
        np.random.shuffle(types)
        self.is_excit = torch.tensor(types == 'E', device=device, dtype=torch.bool)

        beta_vec = torch.empty(N, device=device)
        beta_vec[self.is_excit] = BETA_E
        beta_vec[~self.is_excit] = BETA_I
        self.lif = snn.Leaky(beta=beta_vec, threshold=U_THR,
                             reset_mechanism="subtract", reset_delay=False)


        coords = torch.stack(torch.meshgrid(
            torch.arange(RESERVOIR[0], device=device),
            torch.arange(RESERVOIR[1], device=device),
            torch.arange(RESERVOIR[2], device=device),
            indexing="ij"), dim=-1).view(-1, 3)
        distances = torch.cdist(coords.float(), coords.float())

        nt = self.is_excit
        prob = torch.zeros((N, N), device=device)
        prob[nt[:, None] & nt[None, :]] = C_VALS['exc_exc']
        prob[nt[:, None] & ~nt[None, :]] = C_VALS['exc_inh']
        prob[~nt[:, None] & nt[None, :]] = C_VALS['inh_exc']
        prob[~nt[:, None] & ~nt[None, :]] = C_VALS['inh_inh']
        prob = (prob * torch.exp(-(distances / LAMBDA_VAL) ** 2)).clamp(0.0, 1.0)

        conn = (torch.rand(N, N, device=device) < prob).float()
        conn.fill_diagonal_(0.0)

        preE, postE = nt[:, None], nt[None, :]
        masks = [(preE & postE).float(), (preE & ~postE).float(),
                 (~preE & postE).float(), (~preE & ~postE).float()]

        def gamma_matrix(rate_parameter):
            return torch.distributions.Gamma(concentration=k, rate=rate_parameter / k).sample((N, N)).to(device)

        Wmag = sum(gamma_matrix(MU_RSV[i]) * masks[i] for i in range(4))
        Wmag = Wmag * conn
        Wmag[~nt, :] *= -1.0
        fan_in = conn.sum(dim=0, keepdim=True).clamp_min(1.0)
        self.rsv_weights = (G_REC * Wmag / fan_in).detach()

        self.coords, self.distances, self.prob_matrix = coords, distances, prob


def run_liquid(seed, spikes_mm, N, T_in, C_in, device):

    mu_in = RHO * (1 - BETA_E) * U_THR / (A_IN * P_IN)
    model = LiquidStateMachine3D(C_in, mu_in, seed, device).to(device).eval()

    n_neurons = model.total_neurons
    L = (NUM_STEPS - WIN) // STRIDE + 1
    F = n_neurons * L

    dtype_out = np.float16 if SAVE_TO_DISK else np.float32
    if SAVE_TO_DISK:
        os.makedirs(STATE_DIR, exist_ok=True)
        path = os.path.join(STATE_DIR, f"states_seed{seed}.dat")
        states = np.memmap(path, mode="w+", dtype=dtype_out, shape=(N, F))
    else:
        states = np.empty((N, F), dtype=dtype_out)

    with torch.no_grad():
        for s in tqdm(range(0, N, BATCH), desc=f"Liquid seed={seed}"):
            e = min(s + BATCH, N)
            xb = torch.from_numpy(np.asarray(spikes_mm[s:e])).float().to(device)
            bs = xb.shape[0]

            spk = torch.zeros(bs, n_neurons, device=device)
            mem = torch.zeros(bs, n_neurons, device=device)
            zero_in = torch.zeros(bs, C_in, device=device)


            rates = torch.zeros(bs, L, n_neurons, device=device)

            for t in range(NUM_STEPS):
                x_t = xb[:, t, :] if t < T_in else zero_in
                I = (x_t @ model.input_rsv_weights +
                     spk @ model.rsv_weights) * DT
                spk, mem = model.lif(I, mem)
                w = t // STRIDE
                if w < L:
                    rates[:, w, :] += spk

            rates /= WIN
            states[s:e] = rates.reshape(bs, F).cpu().numpy().astype(dtype_out)

            del xb, spk, mem, rates
            torch.cuda.empty_cache()

    if SAVE_TO_DISK:
        states.flush()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return states, F


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("ExpIntraInter"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=BATCH)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.batch_size < 1:
        parser.error("Seeds must be unique and batch size must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available.")
    if not SAVE_TO_DISK:
        parser.error("The file-based workflow requires SAVE_TO_DISK=True.")
    DATA_DIR = args.work_dir / "data"
    STATE_DIR = args.work_dir / "states"
    BATCH = args.batch_size
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    print("Device:", device)

    import json
    with open(os.path.join(DATA_DIR, "meta.json")) as file:
        meta = json.load(file)
    N, T_in, C_in = meta["N"], meta["T"], meta["C"]

    spikes_mm = np.memmap(os.path.join(DATA_DIR, "spikes_all.dat"),
                          mode="r", dtype=np.uint8, shape=(N, T_in, C_in))

    seeds = args.seeds

    for seed in seeds:
        _, F = run_liquid(seed, spikes_mm, N, T_in, C_in, device)
        print(f"  seed {seed}: states ready, F = {F}")

    print("\nCompleted. Next, run run_experiments.py")
