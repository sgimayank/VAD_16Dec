#!/usr/bin/env python3
"""
phase3_multitask_vad.py — Phase 3: Multi-Task VAD Injection (lite variant)

Tests whether NRC-VAD signal helps emotion classification when it is INSIDE
the training loop (vs Phase-2 post-hoc features, which did not improve wF1).

Design:
  - Same roberta-base encoder + shared MLP class head as Phase 1.
  - Auxiliary head: Linear(hidden -> 3) predicting utterance-level mean
    (V, A, D) computed DIRECTLY from the NRC-VAD lexicon over content words
    (no MLM masking needed -> cheap, uses ALL train rows).
  - Loss = CE + lambda * MSE(standardized VAD), lambda in {0, .1, .3, 1}.
    lambda=0 reproduces the Phase-1 baseline.
  - VAD loss only on utterances with >=1 lexicon-covered content word.
  - Early stop on val wF1; report test wF1/acc/macroF1 + per-class recall
    (focused on known confusion pairs) + VAD-head R^2 diagnostic.

Colab :  git clone --depth 1 https://github.com/sgimayank/VAD_16Dec.git /content/VAD_16Dec
         python /content/VAD_16Dec/phase3_multitask_vad.py            # after phase1
Local  :  python phase3_multitask_vad.py
"""
import os, re, gc, json, random, zipfile, tarfile, urllib.request, warnings, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score)

hf_logging.set_verbosity_error()
warnings.filterwarnings('ignore')

# ---------------- config ----------------
SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE, '|', torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', flush=True)

OUT = Path(os.environ.get('P1_OUT', '/content/outputs'))
REPO = Path(__file__).resolve().parent
for ds in ['iemocap', 'meld']:
    (OUT / ds).mkdir(parents=True, exist_ok=True)
(OUT / 'phase3').mkdir(parents=True, exist_ok=True)

MODEL_NAME = 'roberta-base'
MAX_LEN = 128
BATCH = 16
ACCUM = 2
EPOCHS = 5
PATIENCE = 2
LR_ENC, LR_HEAD, WD = 2e-5, 1e-4, 0.01
WARMUP_FRAC = 0.10
LAMBDAS = [float(x) for x in os.environ.get('P3_LAMBDAS', '0.0,0.1,0.3,1.0').split(',')]
P3_DATASETS = [d.strip() for d in os.environ.get('P3_DATASETS', 'iemocap,meld').split(',') if d.strip()]

IEM_CLASSES = ['happy', 'sad', 'neutral', 'angry', 'excited', 'frustrated']
MELD_CLASSES = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
IEM_LABEL_MAP = {
    'neutral': 'neutral', 'anger': 'angry', 'frustration': 'frustrated',
    'sadness': 'sad', 'happiness': 'happy', 'excited': 'excited',
}
# confusion pairs to highlight in per-class recall reporting
FOCUS_PAIRS = {
    'iemocap': [('happy', 'excited'), ('excited', 'happy'),
                ('frustrated', 'neutral'), ('neutral', 'frustrated'),
                ('frustrated', 'angry'), ('angry', 'frustrated')],
    'meld':    [('joy', 'neutral'), ('neutral', 'joy'),
                ('anger', 'neutral'), ('neutral', 'anger'),
                ('sadness', 'neutral'), ('neutral', 'sadness')],
}

# ---------------- NRC-VAD lexicon (for utterance-level targets) ----------------
import string
PUNCT_STRIP = string.punctuation + '‘’“”–—…'
STOPWORDS = frozenset('''i me my we our you your he him his she her it its they them their
this that these those am is are was were be been being have has had having do does did doing
a an the and but if or because as until while of at by for with about against between into
through during before after above below to from up down in out on off over under again further
then once here there when where why how all any both each few more most other some such no nor
not only own same so than too very s t can will just don should now'''.split())

def load_vad_txt(path):
    out = {}
    for line in open(path, encoding='utf-8', errors='ignore'):
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            v, a, d = float(parts[-3]), float(parts[-2]), float(parts[-1])
        except ValueError:
            continue
        term = ' '.join(parts[:-3]).strip().lower()
        if term:
            out[term] = (v, a, d)
    return out

def find_lexicon():
    cands = [
        REPO / 'lexicon' / 'unigrams-NRC-VAD-Lexicon-v2.1.txt',
        Path('/content/data/nrc_lexicon/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt'),
        Path('/content/data/nrc_lexicon/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt'),
        Path('/content/VAD_16Dec/lexicon/unigrams-NRC-VAD-Lexicon-v2.1.txt'),
    ]
    if Path('/content/data/nrc_lexicon').exists():
        cands += sorted(Path('/content/data/nrc_lexicon').rglob('unigrams-NRC-VAD-Lexicon-v2.1.txt'))
    seen = set()
    for p in cands:
        if p.exists() and str(p) not in seen:
            seen.add(str(p))
            d = load_vad_txt(p)
            if len(d) > 5000:
                return d, p
    raise SystemExit('NRC-VAD lexicon not found (expected lexicon/unigrams-NRC-VAD-Lexicon-v2.1.txt in repo)')

VAD, VAD_PATH = find_lexicon()
_vals = np.array(list(VAD.values()))
if _vals.min() < 0:
    VAD = {w: tuple((x + 1) / 2 for x in t) for w, t in VAD.items()}
print(f'VAD lexicon: {VAD_PATH} | vocab={len(VAD)}', flush=True)

def lex_lookup(word):
    cands = [word, word.replace("'", '').replace('’', '')]
    for suf, repl in [('ies', 'y'), ('ing', ''), ('ied', 'y'), ('ed', ''), ('es', ''), ('s', '')]:
        if word.endswith(suf):
            stem = word[:-len(suf)] + repl
            cands += [stem]
            if suf in ('ing', 'ed') and len(stem) >= 2 and stem[-1] == stem[-2]:
                cands.append(stem[:-1])
            cands.append(stem + 'e')
    seen = set()
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            if c in VAD:
                return c, VAD[c]
    return None, None

def utterance_vad_target(text):
    """Mean (V,A,D) over lexicon-covered content words; None if no coverage."""
    vs, acs, ds = [], [], []
    for m in re.finditer(r'\S+', str(text)):
        clean = m.group(0).strip(PUNCT_STRIP)
        if not clean or not any(ch.isalpha() for ch in clean):
            continue
        key = clean.lower()
        if key in STOPWORDS:
            continue
        form, vad = lex_lookup(key)
        if vad is None:
            continue
        vs.append(vad[0]); acs.append(vad[1]); ds.append(vad[2])
    if not vs:
        return None
    return np.array([np.mean(vs), np.mean(acs), np.mean(ds)], dtype=np.float32)

# ---------------- data loaders (same as phase1) ----------------
IEM_TAR_CANDIDATES = ['/content/iemocap_text_audio.tar.gz', '/content/iemocap_audio.tar.gz']
IEM_DRIVE_IDS = ['1SEmJYIyRaowZ03x8X4uHcdBPYsAcjxhJ',
                 '1Qa9sM7RTJxveBUmCygjb4TnAM39_xwV5',
                 '1s1S6phAeJfNdAwglV8TSSCIafdwIAY6m']
EMOTIONS_JSON_URL = ('https://raw.githubusercontent.com/tae898/multimodal-datasets'
                     '/main/IEMOCAP/emotions.json')

def _drive_tar_candidates():
    base = Path('/content/drive/MyDrive')
    if not base.exists():
        return []
    cands = []
    for folder in ['DatabaseSource', 'PhD_Source/Database', 'Database']:
        for name in ['iemocap_text_audio.tar.gz', 'iemocap_audio.tar.gz']:
            cands.append(base / folder / name)
    for p in base.glob('*/iemocap_text_audio.tar.gz'):
        cands.append(p)
    for p in base.glob('*/iemocap_audio.tar.gz'):
        cands.append(p)
    return cands

def get_iemocap_tar():
    for c in IEM_TAR_CANDIDATES:
        if Path(c).exists() and Path(c).stat().st_size > 1e9:
            return Path(c)
    for c in _drive_tar_candidates():
        if c.exists() and c.stat().st_size > 1e9:
            print('using Drive tar:', c, flush=True)
            return c
    dest = Path('/content/iemocap_text_audio.tar.gz')
    for fid in IEM_DRIVE_IDS:
        try:
            import gdown
            gdown.download(id=fid, output=str(dest), quiet=True)
            if dest.exists() and dest.stat().st_size > 1e9:
                return dest
        except Exception:
            pass
    raise SystemExit('IEMOCAP tar not found — run phase1_roberta.py first or place tar in /content')

def extract_transcripts(tar_path):
    cache = Path('/content/iemocap_transcripts.json')
    if cache.exists():
        return json.load(open(cache))
    raw = Path('/content/iemocap_transcripts_txt')
    raw.mkdir(exist_ok=True)
    LINE = re.compile(r'^(\S+) \[[\d.]+-[\d.]+\]: (.*)$')
    trans = {}
    with tarfile.open(tar_path, 'r:gz') as tf:
        members = [m for m in tf if m.isfile() and m.name.endswith('.txt') and '/dialog/' in m.name]
        tf.extractall(raw, members=members, filter='data')
    txt_files = []
    for root, _, files in os.walk(raw):
        for fn in files:
            if fn.endswith('.txt'):
                txt_files.append(os.path.join(root, fn))
    txt_files.sort(key=lambda p: 0 if 'transcriptions' in p.lower() else 1)
    for path in txt_files:
        for line in open(path, errors='ignore'):
            m = LINE.match(line.strip())
            if m and m.group(1) not in trans:
                trans[m.group(1)] = m.group(2).strip()
    json.dump(trans, open(cache, 'w'))
    return trans

def load_iemocap():
    gj = Path('/content/emotions.json')
    if not gj.exists():
        urllib.request.urlretrieve(EMOTIONS_JSON_URL, gj)
    data = json.load(open(gj))
    trans = extract_transcripts(get_iemocap_tar())
    rows = []
    for split_key in ['train', 'val', 'test']:
        for uid, emo in data.get(split_key, {}).items():
            lab = IEM_LABEL_MAP.get(emo)
            if lab is None:
                continue
            side = 'test' if split_key == 'test' else 'trainval'
            rows.append(dict(utterance_id=uid, split_key=side,
                             text=trans.get(uid, ''), true_label=lab))
    df = pd.DataFrame(rows)
    cov = (df.text.str.len() > 0).mean()
    print(f'IEMOCAP transcript coverage: {cov:.1%} non-empty', flush=True)
    assert cov > 0.95, (f'IEMOCAP transcript coverage {cov:.1%} < 95% — '
                        'tar layout or regex drift? aborting before training')
    pool = df[df.split_key == 'trainval'].drop(columns='split_key')
    te = df[df.split_key == 'test'].drop(columns='split_key')
    tr, va = train_test_split(pool, test_size=0.10, stratify=pool.true_label,
                              random_state=SEED)
    print(f'IEMOCAP: train={len(tr)} val={len(va)} test={len(te)}', flush=True)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)

MELD_BASE = 'https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD'

def load_meld():
    raw = Path('/content/meld_csv'); raw.mkdir(exist_ok=True)
    dfs = {}
    for name in ['train_sent_emo', 'dev_sent_emo', 'test_sent_emo']:
        p = raw / f'{name}.csv'
        if not p.exists() or p.stat().st_size < 10_000:
            urllib.request.urlretrieve(f'{MELD_BASE}/{name}.csv', p)
        dfs[name.split('_')[0]] = pd.read_csv(p, encoding='utf-8')
        assert len(dfs[name.split('_')[0]]) > 500, \
            f'{name}.csv suspiciously small ({len(dfs[name.split("_")[0]])} rows) — truncated download?'
    def norm(d):
        d = d.copy()
        d['utterance_id'] = ('dia' + d['Dialogue_ID'].astype(str) +
                             '_utt' + d['Utterance_ID'].astype(str))
        d['text'] = d['Utterance'].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
        d['true_label'] = d['Emotion'].astype(str).str.lower()
        return d[['utterance_id', 'text', 'true_label']]
    tr, va, te = norm(dfs['train']), norm(dfs['dev']), norm(dfs['test'])
    print(f'MELD: train={len(tr)} val={len(va)} test={len(te)}', flush=True)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)

# ---------------- model + training ----------------
class EmodDataset(Dataset):
    def __init__(self, texts, tok, max_len=MAX_LEN):
        self.enc = tok(list(texts), truncation=True, max_length=max_len)
        self.n = len(texts)
    def __len__(self): return self.n
    def __getitem__(self, i):
        return dict(input_ids=self.enc['input_ids'][i],
                    attention_mask=self.enc['attention_mask'][i])

def collate(batch, pad_id):
    L = max(len(b['input_ids']) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    msk = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b['input_ids'])] = torch.tensor(b['input_ids'])
        msk[i, :len(b['attention_mask'])] = torch.tensor(b['attention_mask'])
    return ids, msk

class MultiTaskModel(nn.Module):
    def __init__(self, model_name, ncls):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name,
                                                 attn_implementation='sdpa')
        h = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(h, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(256, ncls))
        self.vad_head = nn.Linear(h, 3)
    def forward(self, ids, mask):
        out = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(pooled), self.vad_head(pooled)

def add_vad_targets(df):
    """Attach standardized-ready raw VAD targets + coverage mask."""
    targs = [utterance_vad_target(t) for t in df.text]
    df = df.copy()
    df['vad_t'] = [t if t is not None else [np.nan] * 3 for t in targs]
    df['has_vad'] = [t is not None for t in targs]
    return df

def make_loaders(tr, tok, l2i, vad_mu=None, vad_sd=None):
    pad_id = tok.pad_token_id
    ds = EmodDataset(tr.text.tolist(), tok)
    ycls = tr.true_label.map(l2i).values
    yvad = np.stack(tr.vad_t.values).astype(np.float32)
    hvm = tr.has_vad.values
    if vad_mu is not None:
        yvad = (yvad - vad_mu) / vad_sd
    class DS2(Dataset):
        def __len__(self): return len(ds)
        def __getitem__(self, i):
            b = ds[i]
            b['label'] = int(ycls[i]); b['vad'] = yvad[i]; b['hvm'] = bool(hvm[i])
            return b
    def cf(batch):
        ids, msk = collate(batch, pad_id)
        return (ids, msk,
                torch.tensor([b['label'] for b in batch], dtype=torch.long),
                torch.tensor([b['vad'] for b in batch], dtype=torch.float32),
                torch.tensor([b['hvm'] for b in batch], dtype=torch.bool))
    return DataLoader(DS2(), batch_size=BATCH, shuffle=True,
                      num_workers=2, collate_fn=cf, drop_last=False)

@torch.no_grad()
def predict(model, tok, df, classes, l2i, bs=64):
    model.eval()
    pad_id = tok.pad_token_id
    ds = EmodDataset(df.text.tolist(), tok)
    ys = df.true_label.map(l2i).values
    probs_all, vad_all = [], []
    for i in range(0, len(ds), bs):
        batch = [ds[j] for j in range(i, min(i + bs, len(ds)))]
        ids, msk = collate(batch, pad_id)
        with torch.autocast('cuda', dtype=torch.float16, enabled=(DEVICE == 'cuda')):
            logits, vpred = model(ids.to(DEVICE), msk.to(DEVICE))
        probs_all.append(torch.softmax(logits.float(), -1).cpu().numpy())
        vad_all.append(vpred.float().cpu().numpy())
    P = np.concatenate(probs_all); VP = np.concatenate(vad_all)
    pred_idx = P.argmax(1)
    order = np.argsort(-P, axis=1)
    return pd.DataFrame({
        'utterance_id': df.utterance_id.values, 'text': df.text.values,
        'true_label': df.true_label.values,
        'pred_label': [classes[i] for i in pred_idx],
        'is_correct': (pred_idx == ys),
        'margin': P[np.arange(len(P)), order[:, 0]] - P[np.arange(len(P)), order[:, 1]],
        'vad_pred_V': VP[:, 0], 'vad_pred_A': VP[:, 1], 'vad_pred_D': VP[:, 2],
    })

def r2_score(y, p):
    ss_res = ((y - p) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')

def train_one_model(train_df, val_df, test_df, classes, tag, lam):
    """Returns (test_preds_df, metrics_dict, vad_r2_list)."""
    l2i = {c: i for i, c in enumerate(classes)}
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = MultiTaskModel(MODEL_NAME, len(classes)).to(DEVICE)

    # VAD target standardization from covered TRAIN utterances
    tr_cov = train_df[train_df.has_vad]
    cov_arr = np.stack(tr_cov.vad_t.values).astype(np.float32) if len(tr_cov) else np.zeros((0, 3))
    vad_mu = cov_arr.mean(0) if len(tr_cov) else np.zeros(3)
    vad_sd = cov_arr.std(0) + 1e-6 if len(tr_cov) else np.ones(3)
    vad_mu_t = torch.tensor(vad_mu, device=DEVICE)
    vad_sd_t = torch.tensor(vad_sd, device=DEVICE)

    enc_params = list(model.encoder.parameters())
    head_params = list(model.head.parameters()) + list(model.vad_head.parameters())
    opt = torch.optim.AdamW([
        {'params': enc_params, 'lr': LR_ENC},
        {'params': head_params, 'lr': LR_HEAD},
    ], weight_decay=WD)

    tr_loader = make_loaders(train_df, tok, l2i, vad_mu, vad_sd)
    opt_steps_per_epoch = (len(tr_loader) + ACCUM - 1) // ACCUM
    total_steps = EPOCHS * opt_steps_per_epoch
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP_FRAC * total_steps), total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE == 'cuda'))
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()

    yva = val_df.true_label.map(l2i).values
    best_wf1, best_state, bad = -1.0, None, 0
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train(); tot_ce, tot_vad, nb, nvb = 0.0, 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for step, (ids, msk, yb, yvad, hvm) in enumerate(tr_loader):
            ids, msk = ids.to(DEVICE), msk.to(DEVICE)
            yb, yvad, hvm = yb.to(DEVICE), yvad.to(DEVICE), hvm.to(DEVICE)
            with torch.autocast('cuda', dtype=torch.float16, enabled=(DEVICE == 'cuda')):
                logits, vpred = model(ids, msk)
                loss_ce = ce(logits, yb)
                loss = loss_ce
                if lam > 0 and hvm.any():
                    # hvm indexes rows with VAD coverage; yvad already standardized
                    loss_vad = mse(vpred[hvm], yvad[hvm])
                    loss = loss_ce + lam * loss_vad
                else:
                    loss_vad = torch.tensor(0.0, device=DEVICE)
                loss = loss / ACCUM
            scaler.scale(loss).backward()
            if (step + 1) % ACCUM == 0 or (step + 1) == len(tr_loader):
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            tot_ce += loss_ce.item(); tot_vad += float(loss_vad); nb += 1
            nvb += int(hvm.sum())
        pv = predict(model, tok, val_df, classes, l2i)
        vw = f1_score(yva, pv['pred_label'].map(l2i).values, average='weighted')
        va_acc = accuracy_score(yva, pv['pred_label'].map(l2i).values)
        print(f'  [{tag}/lam={lam}] ep{ep}/{EPOCHS} ce={tot_ce/max(nb,1):.4f} '
              f'vad={tot_vad/max(nb,1):.4f} val_wF1={vw:.4f} val_acc={va_acc:.4f} '
              f'({(time.time()-t0)/60:.1f}min)', flush=True)
        if vw > best_wf1:
            best_wf1, bad = vw, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f'  [{tag}/lam={lam}] early stop ep{ep}', flush=True)
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    test_preds = predict(model, tok, test_df, classes, l2i)

    # VAD-head diagnostic: R^2 per dim on covered test utts
    te_cov = test_df[test_df.has_vad]
    vad_r2 = [float('nan')] * 3
    if len(te_cov):
        sub = test_preds.set_index('utterance_id').loc[te_cov.utterance_id]
        yt = np.stack(te_cov.vad_t.values)  # raw [0,1]
        yp = sub[['vad_pred_V', 'vad_pred_A', 'vad_pred_D']].values * vad_sd + vad_mu
        vad_r2 = [r2_score(yt[:, j], yp[:, j]) for j in range(3)]

    del model, opt, sched, tr_loader
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return test_preds, best_wf1, vad_r2, vad_mu, vad_sd

# ---------------- run ----------------
print('=' * 70, flush=True)
print('PHASE 3 — Multi-Task VAD Injection (lexicon-mean targets)', flush=True)
print('=' * 70, flush=True)

results = []
_ALL = [('iemocap', load_iemocap, IEM_CLASSES),
        ('meld', load_meld, MELD_CLASSES)]
for tag, loader, classes in [t for t in _ALL if t[0] in P3_DATASETS]:
    tr, va, te = loader()
    tr = add_vad_targets(tr); va = add_vad_targets(va); te = add_vad_targets(te)
    for split_name, d in [('train', tr), ('val', va), ('test', te)]:
        cov = d.has_vad.mean()
        print(f'[{tag}/{split_name}] VAD coverage: {d.has_vad.sum()}/{len(d)} ({cov:.1%})', flush=True)

    ds_results = {}
    for lam in LAMBDAS:
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        if DEVICE == 'cuda': torch.cuda.manual_seed_all(SEED)
        tp, bw, r2s, vmu, vsd = train_one_model(tr, va, te, classes, tag, lam)
        yte = te.true_label.values; ypr = tp.pred_label.values
        m = dict(acc=accuracy_score(yte, ypr),
                 wf1=f1_score(yte, ypr, average='weighted'),
                 macroF1=f1_score(yte, ypr, average='macro'))
        # per-class recall
        rec = {}
        for c in classes:
            mask = yte == c
            rec[c] = float((ypr[mask] == c).mean()) if mask.sum() else float('nan')
        ds_results[lam] = dict(preds=tp, metrics=m, recalls=rec,
                               vad_r2=r2s, best_val_wf1=bw)
        print(f'  [{tag}/lam={lam}] TEST acc={m["acc"]:.4f} wF1={m["wf1"]:.4f} '
              f'macroF1={m["macroF1"]:.4f} | vadR2(V/A/D)='
              f'{["%.3f" % x for x in r2s]}', flush=True)
        tp.to_csv(OUT / tag / f'phase3_preds_lam{lam}.csv', index=False)
        del tp; gc.collect()

    # ---- report ----
    # lambda is selected on VAL wF1 (early-stop best), over ALL lambdas incl. 0.0 —
    # never on test metrics.
    print(f'\n===== {tag}: val wF1 (selection) vs test wF1 =====')
    print(pd.DataFrame({f'lam={l}': [ds_results[l]['best_val_wf1'],
                                    ds_results[l]['metrics']['wf1']]
                        for l in LAMBDAS},
                       index=['val_wF1', 'test_wF1']).round(4).to_string())
    print(f'\n===== {tag}: per-class recall by lambda =====')
    rec_df = pd.DataFrame({f'lam={l}': ds_results[l]['recalls'] for l in LAMBDAS})
    print(rec_df.round(4).to_string())
    best_lam = max(LAMBDAS, key=lambda l: ds_results[l]['best_val_wf1'])
    test_best = max(LAMBDAS, key=lambda l: ds_results[l]['metrics']['wf1'])
    if test_best != best_lam:
        print(f'  [NOTE] test-best lambda={test_best} differs from val-best '
              f'lambda={best_lam}; reporting val-best (no test leakage).')
    base = ds_results[0.0]['preds']; alt = ds_results[best_lam]['preds']
    print(f'\n[{tag}] best lambda={best_lam} by VAL wF1='
          f'{ds_results[best_lam]["best_val_wf1"]:.4f} (test wF1='
          f'{ds_results[best_lam]["metrics"]["wf1"]:.4f} vs baseline '
          f'{ds_results[0.0]["metrics"]["wf1"]:.4f})')
    if best_lam == 0.0:
        print('  (val-best is the baseline: VAD aux task did not help)')
    for a, b in FOCUS_PAIRS[tag]:
        n_base = int(((base.true_label == a) & (base.pred_label == b)).sum())
        n_alt = int(((alt.true_label == a) & (alt.pred_label == b)).sum())
        print(f'  {a}->{b}: baseline n={n_base} -> lam={best_lam} n={n_alt}')
    for lam in LAMBDAS:
        r = ds_results[lam]
        results.append(dict(dataset=tag, lam=lam,
                            acc=round(r['metrics']['acc'], 4),
                            wf1=round(r['metrics']['wf1'], 4),
                            macroF1=round(r['metrics']['macroF1'], 4),
                            best_val_wf1=round(r['best_val_wf1'], 4),
                            vad_r2_V=round(r['vad_r2'][0], 4) if not np.isnan(r['vad_r2'][0]) else np.nan,
                            vad_r2_A=round(r['vad_r2'][1], 4) if not np.isnan(r['vad_r2'][1]) else np.nan,
                            vad_r2_D=round(r['vad_r2'][2], 4) if not np.isnan(r['vad_r2'][2]) else np.nan))

res_df = pd.DataFrame(results)
print('\n================ PHASE 3 SUMMARY ================')
print(res_df.to_string(index=False))
res_df.to_csv(OUT / 'phase3' / 'phase3_multitask_results.csv', index=False)
print('\nDONE.')
