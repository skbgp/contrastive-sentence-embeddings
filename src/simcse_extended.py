"""
SimCSE, extended: unsupervised vs supervised, frozen BERT vs top-4 layers tuned.

Grid (each cell = training mode x encoder tuning):
  mode    : unsup (same sentence twice, dropout noise is the positive)
            sup   (SNLI premise -> entailment hypothesis is the positive,
                   contradiction hypothesis is a hard negative)
  tuning  : frozen (only the projection head trains)
            top4   (top 4 BERT layers also train, with a 50x smaller learning rate)

Protocol
  1. Search on STS-B *dev*: temperature x pooling x projection head, seed 42, per cell.
  2. Best config per cell (by dev) is re-trained with 4 seeds and scored on STS-B *test*.
  3. A no-training reference (raw BERT mean pooling) is reported for context.

Outputs (in the working directory): simcse_runs.csv, simcse_results.md
"""

import gc
import itertools
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "bert-base-uncased"
EMB_DIM = 128
BATCH = 64
MAX_LEN = 64
EPOCHS = 1
MAX_TRAIN = 50_000
HEAD_LR = 1e-3
ENC_LR = HEAD_LR / 50          # 50x smaller learning rate for the tuned BERT layers
N_TUNED_LAYERS = 4
SEARCH_SEED = 42
FINAL_SEEDS = [42, 43, 44, 45]
TEMPS = [0.05, 0.1]
POOLINGS = ["mean", "cls"]
PROJECTIONS = ["nonlinear", "linear"]
CELLS = [("unsup", "frozen"), ("unsup", "top4"), ("sup", "frozen"), ("sup", "top4")]
RUNS_CSV = "simcse_runs.csv"
RESULTS_MD = "simcse_results.md"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"
print("device:", DEVICE)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ data

def load_snli():
    """Returns unique premises (unsup) and (premise, entailment, contradiction) triplets (sup)."""
    ds = load_dataset("stanfordnlp/snli", split="train")
    ent, con, order = {}, {}, []
    for ex in ds:
        p, h, y = ex["premise"].strip(), ex["hypothesis"].strip(), ex["label"]
        if not p or not h or y == -1:
            continue
        if p not in ent and p not in con:
            order.append(p)
        if y == 0:
            ent.setdefault(p, h)
        elif y == 2:
            con.setdefault(p, h)
    premises = order[:MAX_TRAIN]
    triplets = [(p, ent[p], con[p]) for p in order if p in ent and p in con][:MAX_TRAIN]
    print(f"unique premises: {len(premises):,} | triplets: {len(triplets):,}")
    return premises, triplets


def load_stsb(split):
    ds = load_dataset("sentence-transformers/stsb", split=split)
    return list(ds["sentence1"]), list(ds["sentence2"]), np.array(ds["score"])


# ------------------------------------------------------------------ model

class Encoder(nn.Module):
    def __init__(self, pooling, projection, tuning):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        self.pooling, self.tuning = pooling, tuning
        for p in self.bert.parameters():
            p.requires_grad = False
        if tuning == "top4":
            for layer in self.bert.encoder.layer[-N_TUNED_LAYERS:]:
                for p in layer.parameters():
                    p.requires_grad = True
        h = self.bert.config.hidden_size
        if projection == "nonlinear":
            self.head = nn.Sequential(nn.Linear(h, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, EMB_DIM))
        else:
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, EMB_DIM))

    def pool(self, out, mask):
        if self.pooling == "cls":
            return out[:, 0]
        m = mask.unsqueeze(-1).float()
        return (out * m).sum(1) / m.sum(1).clamp(min=1e-9)

    def forward(self, ids, mask, use_head=True):
        if self.tuning == "frozen":
            with torch.no_grad():     # BERT dropout is still active in train mode
                out = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        else:
            out = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = self.pool(out, mask)
        return self.head(pooled) if use_head else pooled

    def param_groups(self):
        groups = [{"params": list(self.head.parameters()), "lr": HEAD_LR}]
        enc = [p for p in self.bert.parameters() if p.requires_grad]
        if enc:
            groups.append({"params": enc, "lr": ENC_LR})
        return groups


def contrastive_loss(anchor, positive, temperature, negative=None):
    """InfoNCE. Row i's positive is column i; with negatives, columns B..2B-1 are hard negatives."""
    a = F.normalize(anchor, dim=1)
    cands = positive if negative is None else torch.cat([positive, negative], 0)
    logits = a @ F.normalize(cands, dim=1).T / temperature
    labels = torch.arange(a.size(0), device=a.device)
    return F.cross_entropy(logits, labels)


# ------------------------------------------------------------------ train / eval

def tok(tokenizer, texts):
    enc = tokenizer(list(texts), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)


def train(cfg, tokenizer, premises, triplets):
    set_seed(cfg["seed"])
    model = Encoder(cfg["pooling"], cfg["projection"], cfg["tuning"]).to(DEVICE)
    opt = torch.optim.AdamW(model.param_groups(), weight_decay=0.0)
    scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    data = list(premises) if cfg["mode"] == "unsup" else list(triplets)
    losses = []
    for _ in range(EPOCHS):
        random.shuffle(data)
        model.train()
        for i in range(0, len(data) - BATCH + 1, BATCH):
            batch = data[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=AMP):
                if cfg["mode"] == "unsup":
                    ids, mask = tok(tokenizer, batch)
                    loss = contrastive_loss(model(ids, mask), model(ids, mask), cfg["temperature"])
                else:
                    p, e, c = zip(*batch)
                    loss = contrastive_loss(model(*tok(tokenizer, p)), model(*tok(tokenizer, e)),
                                            cfg["temperature"], model(*tok(tokenizer, c)))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
    return model, float(np.mean(losses[-100:]))


@torch.no_grad()
def embed(model, tokenizer, texts, use_head):
    model.eval()
    out = []
    for i in range(0, len(texts), 256):
        with torch.autocast(device_type="cuda", enabled=AMP):
            out.append(model(*tok(tokenizer, texts[i:i + 256]), use_head=use_head).float().cpu())
    return F.normalize(torch.cat(out), dim=1)


def stsb_score(model, tokenizer, data, use_head=True):
    s1, s2, y = data
    sims = (embed(model, tokenizer, s1, use_head) * embed(model, tokenizer, s2, use_head)).sum(1).numpy()
    return float(spearmanr(y, sims).correlation)


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ main

def main():
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    premises, triplets = load_snli()
    dev, test = load_stsb("validation"), load_stsb("test")

    # reference: BERT with no training at all
    ref = Encoder("mean", "linear", "frozen").to(DEVICE)
    ref_dev, ref_test = stsb_score(ref, tokenizer, dev, False), stsb_score(ref, tokenizer, test, False)
    del ref; free()
    print(f"raw BERT mean pooling: dev {ref_dev:.4f} test {ref_test:.4f}")

    rows = []
    def save():
        pd.DataFrame(rows).to_csv(RUNS_CSV, index=False)

    # 1) search on dev
    best = {}
    for mode, tuning in CELLS:
        for temp, pooling, proj in itertools.product(TEMPS, POOLINGS, PROJECTIONS):
            cfg = dict(phase="search", mode=mode, tuning=tuning, temperature=temp,
                       pooling=pooling, projection=proj, seed=SEARCH_SEED)
            model, loss = train(cfg, tokenizer, premises, triplets)
            cfg.update(train_loss=loss, dev=stsb_score(model, tokenizer, dev))
            rows.append(cfg); save()
            print(f"[{(time.time() - t0) / 60:6.1f} min] {cfg}")
            if (mode, tuning) not in best or cfg["dev"] > best[(mode, tuning)]["dev"]:
                best[(mode, tuning)] = cfg
            del model; free()

    # 2) final: best per cell, 4 seeds, scored on test
    for (mode, tuning), b in best.items():
        for seed in FINAL_SEEDS:
            cfg = dict(phase="final", mode=mode, tuning=tuning, temperature=b["temperature"],
                       pooling=b["pooling"], projection=b["projection"], seed=seed)
            model, loss = train(cfg, tokenizer, premises, triplets)
            cfg.update(train_loss=loss, dev=stsb_score(model, tokenizer, dev),
                       test=stsb_score(model, tokenizer, test),
                       test_nohead=stsb_score(model, tokenizer, test, False) if tuning == "top4" else np.nan)
            rows.append(cfg); save()
            print(f"[{(time.time() - t0) / 60:6.1f} min] {cfg}")
            del model; free()

    # 3) report
    df = pd.DataFrame(rows)
    fin = df[df.phase == "final"]
    L = ["## SimCSE results", "",
         f"Train data: {len(premises):,} unique SNLI premises (unsup) / {len(triplets):,} "
         f"(premise, entailment, contradiction) triplets (sup). 1 epoch, batch {BATCH}. "
         f"Head lr {HEAD_LR}, tuned BERT layers lr {ENC_LR:g} (50x smaller).", "",
         f"Reference, raw BERT mean pooling (no training): dev {ref_dev:.4f}, test {ref_test:.4f}", "",
         "### Final: STS-B test Spearman, mean ± std over 4 seeds (config chosen on dev)", "",
         "| mode | BERT tuning | temp | pooling | head | test | test (head removed) |", "|---|---|---|---|---|---|---|"]
    for (mode, tuning), b in best.items():
        f = fin[(fin["mode"] == mode) & (fin.tuning == tuning)]
        nh = f"{f.test_nohead.mean():.4f} ± {f.test_nohead.std(ddof=1):.4f}" if tuning == "top4" else "n/a"
        L.append(f"| {mode} | {tuning} | {b['temperature']} | {b['pooling']} | {b['projection']} | "
                 f"{f.test.mean():.4f} ± {f.test.std(ddof=1):.4f} | {nh} |")
    L += ["", "### Search: STS-B dev Spearman (seed 42)", "",
          "| mode | BERT tuning | temp | pooling | head | dev |", "|---|---|---|---|---|---|"]
    for _, r in df[df.phase == "search"].sort_values(["mode", "tuning", "dev"], ascending=[True, True, False]).iterrows():
        L.append(f"| {r['mode']} | {r.tuning} | {r.temperature} | {r.pooling} | {r.projection} | {r.dev:.4f} |")
    L += ["", f"Total runtime: {(time.time() - t0) / 60:.0f} min"]
    open(RESULTS_MD, "w").write("\n".join(L) + "\n")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
