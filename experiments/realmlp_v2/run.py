"""RealMLP v2: realmlp_v1 trained for 24 epochs instead of 12 (in v1 every fold and seed was best at its
last epoch). Everything else is unchanged: RealMLP-TD (Holzmüller et al. 2024, "Better by Default") in plain
PyTorch, raw features, 5-fold CV (same folds as xgb_v1); folds share GPUS (5-7), up to 2 folds per GPU.

Follows the paper's default recipe:
- numeric: robust scaling (median / IQR, falls back to min-max) then smooth clipping x / sqrt(1 + (x/3)^2)
- categoricals with <= 8 values: one-hot (binary as one +-1 column); larger ones: 8-dim embeddings
- PBLD numeric embeddings: per feature, cos(2*pi*w*x + b) with 16 frequencies -> linear to 3 dims, concat x
- learnable per-input scaling layer (lr x6), 3 hidden layers of 256, NTP parametrisation,
  parametric SELU, dropout 0.15 with flat-cos schedule, label smoothing 0.1,
  AdamW(betas 0.9/0.95) with the coslog4 learning-rate schedule
- the epoch with the best validation AUC is kept (as xgb_v1 early-stops on the validation fold)
Each fold is trained with several seeds and the predictions (logits) are averaged.

    python run.py              # launch the 5 folds in parallel (on GPUS), then combine
    python run.py --smoke      # 1 epoch, 1 seed on fold 0, to check the pipeline and the speed
    python run.py --fold 2     # one fold on the visible GPU (called by the launcher)
    python run.py --combine    # only combine existing fold outputs
"""
import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "output"
LOGS = HERE.parent.parent / "logs"

CATEGORICAL = ['gender', 'marital_status', 'education_level', 'department', 'job_role', 'work_mode']
ONE_HOT_MAX = 8
EMB_DIM = 8
N_FREQ, FREQ_STD, NUM_EMB_DIM = 16, 0.1, 3
HIDDEN, N_LAYERS = 256, 3
DROPOUT = 0.15
LABEL_SMOOTHING = 0.1
LR, SCALE_LR_FACTOR, BIAS_LR_FACTOR = 0.04, 6.0, 0.1
BATCH = 256
EPOCHS = 24
GPUS = [5, 6, 7]
SEEDS = [0, 1, 2]


# ---------- data ----------
def load():
    train = pd.read_parquet(DATA / "train.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    y = (train.attrition == 'Yes').astype(int).values
    return train, test, y


def get_folds(y):
    fold = np.empty(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        fold[va] = k
    return fold


def encode(train, test):
    """Returns numeric matrix (robust-scaled, smooth-clipped), one-hot matrix, embedding index matrix, and
    the cardinalities of the embedded columns. Scaling uses train + test features (no labels)."""
    both = pd.concat([train.drop(columns='attrition'), test], ignore_index=True)
    numeric = [c for c in both.columns if c not in CATEGORICAL + ['id', 'uses_ai_tools_at_work']]
    x = both[numeric].values.astype(np.float64)
    med = np.median(x, 0)
    q25, q75 = np.quantile(x, [.25, .75], axis=0)
    scale = np.where(q75 > q25, 1 / np.maximum(q75 - q25, 1e-12), 2 / np.maximum(x.max(0) - x.min(0), 1e-12))
    x = (x - med) * scale
    x = x / np.sqrt(1 + (x / 3) ** 2)

    onehot = [np.where(both.uses_ai_tools_at_work.values, 1.0, -1.0)[:, None]]
    emb_idx, cards = [], []
    for c in CATEGORICAL:
        codes, uniq = pd.factorize(both[c], sort=True)
        if len(uniq) == 2:
            onehot.append(np.where(codes == 1, 1.0, -1.0)[:, None])
        elif len(uniq) <= ONE_HOT_MAX:
            onehot.append(np.eye(len(uniq))[codes])
        else:
            emb_idx.append(codes)
            cards.append(len(uniq))
    n = len(train)
    oh = np.concatenate(onehot, 1)
    ei = np.stack(emb_idx, 1) if emb_idx else np.zeros((len(both), 0), int)
    return (x[:n], oh[:n], ei[:n]), (x[n:], oh[n:], ei[n:]), cards, numeric


# ---------- model ----------
class NTPLinear(nn.Module):
    """Neural-tangent parametrisation: weights ~ N(0, 1), scaled by 1/sqrt(fan_in) in the forward pass."""
    def __init__(self, d_in, d_out, zero_init=False):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d_in, d_out) if zero_init else torch.randn(d_in, d_out))
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.mult = 1 / math.sqrt(d_in)

    def forward(self, x):
        return x @ self.weight * self.mult + self.bias


class ParametricSELU(nn.Module):
    """x + alpha * (selu(x) - x), with a learnable alpha per neuron initialised at 1."""
    def __init__(self, d):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x + self.alpha * (F.selu(x) - x)


class PBLD(nn.Module):
    """Periodic-Bias-Linear-DenseNet embedding of each numeric feature."""
    def __init__(self, n_feat):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_feat, N_FREQ) * FREQ_STD)
        self.phase = nn.Parameter(torch.rand(n_feat, N_FREQ) * 2 * math.pi - math.pi)
        self.weight = nn.Parameter(torch.randn(n_feat, N_FREQ, NUM_EMB_DIM) / math.sqrt(N_FREQ))
        self.bias = nn.Parameter(torch.zeros(n_feat, NUM_EMB_DIM))

    def forward(self, x):                                   # x: batch x n_feat
        p = torch.cos(2 * math.pi * x[..., None] * self.freq + self.phase)
        e = torch.einsum('bfk,fkd->bfd', p, self.weight) + self.bias
        return torch.cat([x[..., None], e], -1).flatten(1)  # batch x n_feat * (1 + NUM_EMB_DIM)


class RealMLP(nn.Module):
    def __init__(self, n_num, n_onehot, cards):
        super().__init__()
        self.num_emb = PBLD(n_num)
        self.cat_emb = nn.ModuleList(nn.Embedding(c, EMB_DIM) for c in cards)
        for e in self.cat_emb:
            nn.init.normal_(e.weight)
        d = n_num * (1 + NUM_EMB_DIM) + n_onehot + EMB_DIM * len(cards)
        self.scale = nn.Parameter(torch.ones(d))
        layers = []
        for _ in range(N_LAYERS):
            layers += [NTPLinear(d, HIDDEN), ParametricSELU(HIDDEN), nn.Dropout(DROPOUT)]
            d = HIDDEN
        self.body = nn.Sequential(*layers)
        self.head = NTPLinear(d, 1, zero_init=True)

    def forward(self, xn, xo, xe):
        parts = [self.num_emb(xn), xo] + [e(xe[:, i]) for i, e in enumerate(self.cat_emb)]
        return self.head(self.body(torch.cat(parts, 1) * self.scale)).squeeze(-1)

    def set_dropout(self, p):
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = p


def coslog4(t):                                             # t in [0, 1]: 4 cosine cycles, log-spaced
    return 0.5 * (1 - math.cos(2 * math.pi * math.log2(1 + 15 * t)))


def flat_cos(t):                                            # constant, then cosine decay to 0 in the 2nd half
    return 1.0 if t < 0.5 else 0.5 * (1 + math.cos(math.pi * (2 * t - 1)))


def predict(net, xs, batch=8192):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(xs[0]), batch):
            out.append(net(*(x[i:i + batch] for x in xs)).float())
    return torch.cat(out).cpu().numpy()


def train_one(xs_tr, y_tr, xs_va, y_va, xs_te, cards, seed, epochs, device):
    torch.manual_seed(seed)
    net = RealMLP(xs_tr[0].shape[1], xs_tr[1].shape[1], cards).to(device)
    scale_p = [net.scale]
    bias_p = [p for n, p in net.named_parameters() if n.endswith('bias') and p is not net.scale]
    other_p = [p for p in net.parameters() if all(p is not q for q in scale_p + bias_p)]
    groups = [dict(params=other_p, f=1.0), dict(params=scale_p, f=SCALE_LR_FACTOR), dict(params=bias_p, f=BIAS_LR_FACTOR)]
    opt = torch.optim.AdamW([dict(params=g['params'], lr=LR * g['f']) for g in groups],
                            betas=(0.9, 0.95), weight_decay=0.0)
    n = len(y_tr)
    steps_per_epoch = n // BATCH
    total = epochs * steps_per_epoch
    y_t = torch.tensor(y_tr, dtype=torch.float32, device=device) * (1 - LABEL_SMOOTHING) + LABEL_SMOOTHING / 2
    best = (-1.0, None, None, -1)
    step = 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=device)
        for b in range(steps_per_epoch):
            t = step / total
            for pg, g in zip(opt.param_groups, groups):
                pg['lr'] = LR * g['f'] * coslog4(t)
            net.set_dropout(DROPOUT * flat_cos(t))
            idx = perm[b * BATCH:(b + 1) * BATCH]
            loss = F.binary_cross_entropy_with_logits(net(*(x[idx] for x in xs_tr)), y_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        p_va = predict(net, xs_va)
        auc = roc_auc_score(y_va, p_va)
        if auc > best[0]:
            best = (auc, p_va, predict(net, xs_te), ep)
        print(f"  seed {seed} epoch {ep}: val AUC {auc:.5f}", flush=True)
    return best


def run_fold(k, smoke):
    device = 'cuda'
    train, test, y = load()
    fold = get_folds(y)
    (xn, xo, xe), (tn, to, te), cards, _ = encode(train, test)
    T = lambda a, dt: torch.tensor(a, dtype=dt, device=device)
    tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
    mk = lambda idx: (T(xn[idx], torch.float32), T(xo[idx], torch.float32), T(xe[idx], torch.long))
    xs_te = (T(tn, torch.float32), T(to, torch.float32), T(te, torch.long))
    seeds, epochs = ([0], 1) if smoke else (SEEDS, EPOCHS)
    t0 = time.time()
    va_logits, te_logits, best_eps = [], [], []
    for s in seeds:
        auc, p_va, p_te, ep = train_one(mk(tr), y[tr], mk(va), y[va], xs_te, cards, 1000 * k + s, epochs, device)
        va_logits.append(p_va); te_logits.append(p_te); best_eps.append(ep)
        print(f"fold {k} seed {s}: best epoch {ep}, val AUC {auc:.5f}", flush=True)
    p_va, p_te = np.mean(va_logits, 0), np.mean(te_logits, 0)
    auc = roc_auc_score(y[va], p_va)
    print(f"fold {k}: AUC {auc:.5f} on {len(va):,} rows (seed average) | {(time.time() - t0) / 60:.1f} min", flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"fold{k}{'_smoke' if smoke else ''}.npz", val_idx=va, logit_val=p_va, logit_test=p_te,
             best_epochs=np.array(best_eps))


def combine():
    train, test, y = load()
    oof, test_pred, lines = np.full(len(y), np.nan), np.zeros(len(test)), []
    for k in range(5):
        d = np.load(OUT / f"fold{k}.npz")
        oof[d['val_idx']] = d['logit_val']
        test_pred += d['logit_test'] / 5
        lines.append(f"fold {k}: AUC {roc_auc_score(y[d['val_idx']], d['logit_val']):.5f}  best epochs {d['best_epochs'].tolist()}")
    assert not np.isnan(oof).any()
    sig = lambda z: 1 / (1 + np.exp(-z))
    auc = roc_auc_score(y, oof)
    lines.append(f"OOF AUC: {auc:.5f} on {len(y):,} rows")
    print("\n".join(lines))
    pd.DataFrame({'id': train.id, 'attrition': sig(oof)}).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame({'id': test.id, 'attrition': sig(test_pred)}).to_csv(OUT / "submission.csv", index=False)
    (OUT / "score.txt").write_text(f"{auc:.6f}\n")
    (LOGS / "realmlp_v2.log").write_text("\n".join(lines) + "\n")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--combine', action='store_true')
    a = ap.parse_args()
    if a.fold is not None:
        run_fold(a.fold, a.smoke)
    elif a.smoke:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPUS[0]))
        subprocess.run([sys.executable, __file__, '--fold', '0', '--smoke'], env=env, check=True)
    elif a.combine:
        combine()
    else:
        procs = []
        for k in range(5):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPUS[k % len(GPUS)]))
            log = open(LOGS / f"realmlp_v2_fold{k}.log", 'w')
            procs.append(subprocess.Popen([sys.executable, __file__, '--fold', str(k)], env=env, stdout=log, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in procs]
        if any(codes):
            sys.exit(f"fold exit codes: {codes}; see logs/realmlp_v2_fold*.log")
        combine()
