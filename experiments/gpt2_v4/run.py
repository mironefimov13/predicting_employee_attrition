"""GPT-2 v4: gpt2_v3 (GPT-2 small, pretrained on the original data) with a different fixed column order
(permutation seed 2 instead of 1), so its errors differ from gpt2_v1/v3. Everything else is unchanged.
Runs on GPUs 5-7 (folds 0-1 and 3-4 share GPUs 5 and 6), so it is slower than gpt2_v3.

Recipe from the Kaggle notebook s6e12-gpt-2-reads-a-row-cv-0-83703-oof, now including its first stage:
- Pretraining: before fine-tuning, GPT-2 is trained as a language model on the original data only
  (60 epochs, batch 16, lr 5e-5), with all 28 slots, label included, in a new random order for every row.
  The original data never enters validation or scoring. Every fold repeats the same pretraining.
- Fine-tuning and scoring are exactly as in gpt2_v1 (same folds, seeds, order, 5 epochs, lr 7e-5).
- The vocabulary also covers values that only occur in the original data.

- Each row is written as "<attrition> No <burnout_score> 3.6 <monthly_income> 6472 ...", label first, the
  27 columns in one fixed order. Each column name is one new token, initialised as the mean GPT-2 embedding
  of ", <name> is". Values keep their GPT-2 tokens, so the vocabulary is cut to the tokens in use.
- GPT-2 is fine-tuned as a language model on the training folds (5 epochs, no early stopping).
- Score = log P(row | Yes) - log P(row | No), the log-likelihood ratio. Adding the log prior odds gives
  the log-odds of attrition (Bayes' rule).
- Test values never seen in train are tokenised the same way; their tokens are already in the vocabulary.

Usage:
    python run.py              # launch the 5 folds in parallel (on GPUS), then combine
    python run.py --smoke      # short run on every fold, to check the pipeline and the speed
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
import torch.nn.functional as nnf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
DATA = ROOT / "data"
GPT2_DIR = ROOT / "models" / "gpt2"
OUT = HERE / "output"
LOGS = ROOT / "logs"

N_FOLDS = 5
GPUS = [5, 6, 7]
EPOCHS, BATCH, LR, WARMUP = 5, 64, 7e-5, 300
ORDER_SEED = 2                     # seed of the fixed column order (gpt2_v1/v3: 1)
PRE_EPOCHS, PRE_BATCH, PRE_LR = 60, 16, 5e-5     # pretraining on the original data
SCORE_BATCH = 256
NAME = 100_000                     # NAME + j stands for the name of column j
N_SLOTS = 28                       # label + 27 columns


def read_str(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)      # keep the text exactly as written


def get_folds(y):
    fold = np.empty(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        fold[va] = k
    return fold


class RowCoder:
    """Turns rows into token ids. Built from train and original-data values; test values are tokenised
    the same way."""

    def __init__(self, train, test, orig, tok, device):
        self.tok, self.device = tok, device
        self.feats = [c for c in test.columns if c != "id"]
        self.cols = ["attrition"] + self.feats                          # slot 0 is the label
        assert len(self.cols) == N_SLOTS
        encode = self.encode
        pieces, self.code_tr, self.code_te = [], np.zeros((len(train), N_SLOTS), np.int64), np.zeros((len(test), N_SLOTS), np.int64)
        self.code_og = np.zeros((len(orig), N_SLOTS), np.int64)
        n_train_pieces = 0
        test_only = []
        for j, c in enumerate(self.cols):
            tr_vals = sorted(set(train[c]) | set(orig[c]))
            te_vals = sorted(set(test[c]) - set(tr_vals)) if c in test else []
            where = {v: len(pieces) + i for i, v in enumerate(tr_vals + te_vals)}
            pieces += [[NAME + j] + encode(f" {v}") for v in tr_vals + te_vals]
            test_only += [where[v] for v in te_vals]
            self.code_tr[:, j] = train[c].map(where).values
            self.code_og[:, j] = orig[c].map(where).values
            if c in test:
                self.code_te[:, j] = test[c].map(where).values
            if j == 0:
                self.label = {v: where[v] for v in ("No", "Yes")}
        test_only = set(test_only)
        # vocabulary: tokens of train and original-data values, column names, single-token numbers 0-999 and end-of-text
        numbers = {t for x in range(1000) for s in (str(x), f" {x}") if len(encode(s)) == 1 for t in encode(s)}
        vocab = sorted({tok.eos_token_id} | numbers
                       | {t for i, q in enumerate(pieces) if i not in test_only for t in q})
        missing = {t for i in test_only for t in pieces[i] if t not in set(vocab)}
        assert not missing, f"test values use tokens outside the vocabulary: {[tok.decode([t]) for t in missing]}"
        self.vocab, small = vocab, {t: i for i, t in enumerate(vocab)}
        width = max(map(len, pieces))
        self.table = torch.tensor([[small[t] for t in q] + [-1] * (width - len(q)) for q in pieces], device=device)
        self.eos = small[tok.eos_token_id]
        self.n_test_only_values = len(test_only)

    def encode(self, s):
        return self.tok(s, add_special_tokens=False).input_ids

    def to_tokens(self, codes, slots):
        """codes, slots: rows x 28, already in reading order. Returns ids, slot of each token, mask."""
        B = len(codes)
        t = self.table[codes]
        ok = t >= 0
        at = ok.view(B, -1).long().cumsum(1).view_as(ok) - 1
        ln = ok.view(B, -1).sum(1)
        L = int(ln.max()) + 1
        r, k, w = ok.nonzero(as_tuple=True)
        ids = torch.full((B, L), self.eos, device=self.device)
        slot = torch.full((B, L), N_SLOTS, device=self.device)
        ids[r, at[r, k, w]] = t[r, k, w]
        slot[r, at[r, k, w]] = slots[r, k]
        return ids, slot, torch.arange(L, device=self.device)[None] <= ln[:, None]   # keeps one end-of-row token


def new_model(coder, device):
    from transformers import GPT2LMHeadModel
    torch.manual_seed(1000)
    net = GPT2LMHeadModel.from_pretrained(GPT2_DIR, attn_implementation="sdpa")
    E = net.transformer.wte.weight.data
    e = torch.stack([E[t] if t < NAME else E[torch.tensor(coder.encode(f", {coder.cols[t - NAME]} is"))].mean(0)
                     for t in coder.vocab]).clone()
    net.config.vocab_size = len(coder.vocab)
    net.config.use_cache = False
    net.transformer.wte = torch.nn.Embedding(len(coder.vocab), net.config.n_embd)
    net.lm_head = torch.nn.Linear(net.config.n_embd, len(coder.vocab), bias=False)
    net.transformer.wte.weight.data.copy_(e)
    net.lm_head.weight = net.transformer.wte.weight
    return net.to(device)


def log_probs(net, ids):
    with torch.autocast("cuda", dtype=torch.float16):
        out = net(input_ids=ids).logits[:, :-1]
    return -nnf.cross_entropy(out.float().reshape(-1, out.shape[-1]), ids[:, 1:].reshape(-1),
                              reduction="none").view(len(ids), -1)


def reading_order(B, device, label_first=True):
    """Label first, then the 27 columns in the notebook's fixed order; or (pretraining) a random order
    of all 28 slots for every row."""
    if not label_first:
        return torch.rand(B, N_SLOTS, device=device).argsort(1)
    fixed = torch.tensor(np.random.default_rng(ORDER_SEED).permutation(N_SLOTS - 1) + 1, device=device)
    return torch.cat([torch.zeros(B, 1, dtype=torch.long, device=device), fixed.expand(B, -1)], 1)


def fit(net, coder, codes, rows, batch, lr, epochs, label_first, max_steps=None, log_every=500):
    net.train()
    device = codes.device
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0., fused=True)
    scaler = torch.amp.GradScaler("cuda")
    per = len(rows) // batch
    total = per * epochs
    s, t0, recent = 0, time.time(), []
    while s < total:
        perm = rows[torch.randperm(len(rows), device=device)]
        for i in range(0, per * batch, batch):
            if max_steps and s >= max_steps:
                return
            for g in opt.param_groups:
                g["lr"] = lr * min((s + 1) / WARMUP, max(0., (total - s) / max(1, total - WARMUP)))
            r = perm[i:i + batch]
            o = reading_order(len(r), device, label_first)
            ids, _, ok = coder.to_tokens(codes[r].gather(1, o), o)
            m = ok[:, 1:]
            loss = -(log_probs(net, ids) * m).sum() / m.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            s += 1
            recent.append(loss.detach())
            if s % log_every == 0:
                el = time.time() - t0
                print(f"step {s}/{total}  loss {torch.stack(recent).mean().item():.4f}  "
                      f"{s * batch / el:.0f} rows/s  eta {(total - s) * el / s / 60:.0f} min", flush=True)
                recent = []


@torch.no_grad()
def score(net, coder, codes, rows):
    """log P(row | Yes) - log P(row | No), summed over the row (label token excluded)."""
    net.eval()
    device = codes.device
    out = np.zeros(len(rows), np.float64)
    for i in range(0, len(rows), SCORE_BATCH):
        c = codes[rows[i:i + SCORE_BATCH]]
        o = reading_order(len(c), device)
        z = []
        for lab in ("Yes", "No"):
            q = c.clone()
            q[:, 0] = coder.label[lab]
            ids, slot, ok = coder.to_tokens(q.gather(1, o), o)
            by_slot = torch.zeros(len(c), N_SLOTS + 1, device=device).scatter_add_(1, slot[:, 1:], log_probs(net, ids) * ok[:, 1:])
            by_slot[:, 0] = 0
            z.append(by_slot.sum(1))
        out[i:i + len(c)] = (z[0] - z[1]).double().cpu().numpy()
    return out


def run_fold(k, smoke):
    from transformers import AutoTokenizer
    device = "cuda"
    t0 = time.time()
    train, test = read_str(DATA / "train.csv"), read_str(DATA / "test.csv")
    y = (train.attrition == "Yes").astype(int).values
    fold = get_folds(y)
    orig = read_str(DATA / "employee_attrition_hr_2026.csv").drop(columns="employee_id")
    coder = RowCoder(train, test, orig, AutoTokenizer.from_pretrained(GPT2_DIR), device)
    print(f"fold {k}: vocabulary {len(coder.vocab)} tokens, {coder.n_test_only_values} test-only values", flush=True)

    TR, TE = torch.tensor(coder.code_tr, device=device), torch.tensor(coder.code_te, device=device)
    fit_rows = torch.tensor(np.where(fold != k)[0], device=device)
    val_idx = np.where(fold == k)[0]
    test_idx = np.arange(len(test))
    if smoke:
        val_idx, test_idx = val_idx[:5000], test_idx[:2000]

    OG = torch.tensor(coder.code_og, device=device)
    net = new_model(coder, device)
    print("pretraining on the original data", flush=True)
    fit(net, coder, OG, torch.arange(len(OG), device=device), PRE_BATCH, PRE_LR, PRE_EPOCHS, label_first=False,
        max_steps=300 if smoke else None, log_every=50 if smoke else 1000)
    t_pre = time.time()
    print("fine-tuning on the competition data", flush=True)
    torch.manual_seed(1000 + k)
    fit(net, coder, TR, fit_rows, BATCH, LR, EPOCHS, label_first=True,
        max_steps=300 if smoke else None, log_every=50 if smoke else 500)
    t1 = time.time()
    llr_val = score(net, coder, TR, torch.tensor(val_idx, device=device))
    llr_test = score(net, coder, TE, torch.tensor(test_idx, device=device))
    assert np.isfinite(llr_val).all() and np.isfinite(llr_test).all()
    auc = roc_auc_score(y[val_idx], llr_val)
    print(f"fold {k}: AUC {auc:.5f} on {len(val_idx):,} rows | pretrain {(t_pre - t0) / 60:.1f} min, fine-tune {(t1 - t_pre) / 60:.1f} min, "
          f"score {(time.time() - t1) / 60:.1f} min", flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"fold{k}{'_smoke' if smoke else ''}.npz", val_idx=val_idx, llr_val=llr_val,
             test_idx=test_idx, llr_test=llr_test, prior=y[fold != k].mean())


def launch(smoke):
    LOGS.mkdir(exist_ok=True)
    procs = []
    for k in range(N_FOLDS):
        log = open(LOGS / f"gpt2_v4_fold{k}{'_smoke' if smoke else ''}.log", "w")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(GPUS[k % len(GPUS)])}
        cmd = [sys.executable, str(Path(__file__).resolve()), "--fold", str(k)] + (["--smoke"] if smoke else [])
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    assert all(c == 0 for c in codes), f"fold exit codes: {codes} (see logs/gpt2_v4_fold*.log)"


def combine(smoke):
    train = pd.read_parquet(DATA / "train.parquet", columns=["id", "attrition"])
    test_ids = pd.read_parquet(DATA / "test.parquet", columns=["id"]).id.values
    y = (train.attrition == "Yes").astype(int).values
    oof, test_llr, n_val = np.full(len(y), np.nan), np.zeros(len(test_ids)), 0
    lines = []
    for k in range(N_FOLDS):
        f = np.load(OUT / f"fold{k}{'_smoke' if smoke else ''}.npz")
        log_prior = math.log(f["prior"] / (1 - f["prior"]))
        oof[f["val_idx"]] = 1 / (1 + np.exp(-(f["llr_val"] + log_prior)))
        test_llr[f["test_idx"]] += (f["llr_test"] + log_prior) / N_FOLDS
        lines.append(f"fold {k}: AUC {roc_auc_score(y[f['val_idx']], f['llr_val']):.5f}")
    m = ~np.isnan(oof)
    auc = roc_auc_score(y[m], oof[m])
    lines.append(f"OOF AUC: {auc:.5f} on {m.sum():,} rows")
    print("\n".join(lines))
    if smoke:
        print("smoke run: no output files written")
        return
    assert m.all()
    test_pred = 1 / (1 + np.exp(-test_llr))
    pd.DataFrame({"id": train.id, "attrition": oof}).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame({"id": test_ids, "attrition": test_pred}).to_csv(OUT / "submission.csv", index=False)
    (OUT / "score.txt").write_text(f"{auc:.6f}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    if a.fold is not None:
        run_fold(a.fold, a.smoke)
    else:
        if not a.combine:
            launch(a.smoke)
        combine(a.smoke)
