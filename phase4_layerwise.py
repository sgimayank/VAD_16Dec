#!/usr/bin/env python3
"""
phase4_layerwise.py — Phase 4: Layer-Wise Depth Analysis & Weighted Layer Pooling

Part 1: Frozen layer-wise sweep (every 3 layers) on roberta-base [3,6,9,12] and
        roberta-large [3,6,9,12,15,18,21,24] — single forward pass per split,
        mean-pooled embeddings per layer + multi-band concat vectors, then
        LR (C selected on val) and a small MLP probe (early stop on val wF1).
Part 2: End-to-end fine-tuning comparison — final_layer vs truncated_mid_upper
        vs weighted_layer_pooling (learnable softmax mix over every-3rd layers),
        same shared MLP head, T4-safe settings (LLRD+grad-ckpt for large).
Part 3: Cross-variant summary, confusion-pair fix check, zero-cost ensembles.

Outputs: <OUT>/layer_analysis/<dataset>/<model>/  (default OUT=/content/outputs)

Colab :  git clone --depth 1 https://github.com/sgimayank/VAD_16Dec.git /content/VAD_16Dec
         python /content/VAD_16Dec/phase4_layerwise.py
Split :  P4_MODELS=base python phase4_layerwise.py   # run base & large in parallel instances
         P4_MODE=part1|part2|part3                   # run a single part
         P4_OUT=/content/drive/MyDrive/p4out          # share artifacts via Drive
"""
import os, re, gc, json, random, tarfile, urllib.request, warnings, time
import shutil
from datetime import datetime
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
from sklearn.metrics import (f1_score, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

hf_logging.set_verbosity_error()
warnings.filterwarnings('ignore')

# ---------------- config ----------------
SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE, '|', torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', flush=True)

OUT = Path(os.environ.get('P4_OUT', '/content/outputs'))
LA = OUT / 'layer_analysis'
for ds in ['iemocap', 'meld']:
    (LA / ds).mkdir(parents=True, exist_ok=True)

# ---- Drive mirror: every artifact is copied to Drive the moment it is written,
# so a dead Colab runtime loses nothing. On startup, artifacts are restored.
MIRROR = Path(os.environ.get('P4_MIRROR', '/content/drive/MyDrive/p4_artifacts'))
MIRROR_ON = MIRROR.parent.exists()

def log(msg):
    print(f'[{datetime.now().strftime("%H:%M:%S")}] {msg}', flush=True)

def persist(path):
    """Copy a finished artifact into the Drive mirror immediately."""
    if not MIRROR_ON:
        return
    try:
        dst = MIRROR / Path(path).relative_to(OUT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        log(f'  [mirror] {Path(path).relative_to(OUT)}')
    except Exception as e:
        log(f'  [mirror] FAILED {path}: {e}')

def restore_from_mirror():
    """Recover mirrored artifacts into OUT (fresh instance after a crash)."""
    if not MIRROR_ON or not MIRROR.exists():
        return
    n = 0
    for src in sorted(MIRROR.rglob('*')):
        if not src.is_file():
            continue
        dst = OUT / src.relative_to(MIRROR)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(src, dst)
                n += 1
            except Exception as e:
                log(f'  [restore] FAILED {src.name}: {e}')
    if n:
        log(f'[restore] recovered {n} artifact(s) from {MIRROR} -> {OUT}')

restore_from_mirror()
log(f'mirror={"ON -> " + str(MIRROR) if MIRROR_ON else "OFF (mount Drive or set P4_MIRROR)"}')

P4_MODE = os.environ.get('P4_MODE', 'all')
P4_MODELS = [m.strip() for m in os.environ.get('P4_MODELS', 'base,large').split(',') if m.strip()]
P4_DATASETS = [d.strip() for d in os.environ.get('P4_DATASETS', 'iemocap,meld').split(',') if d.strip()]

MODELS = {
    'base': dict(hf='roberta-base', n_layers=12, dim=768,
                 probe_layers=[3, 6, 9, 12],
                 bands=[(1, 4), (5, 8), (9, 12)], mid_band=(6, 9),
                 sel_wlp=[3, 6, 9, 12], default_k=9,
                 ft_bs=16, ft_accum=2, lr_enc=2e-5, llrd=None,
                 ext_bs=64, eval_bs=64),
    'large': dict(hf='roberta-large', n_layers=24, dim=1024,
                  probe_layers=[3, 6, 9, 12, 15, 18, 21, 24],
                  bands=[(1, 8), (9, 16), (17, 24)], mid_band=(12, 18),
                  sel_wlp=[3, 6, 9, 12, 15, 18, 21, 24], default_k=18,
                  ft_bs=8, ft_accum=4, lr_enc=1e-5, llrd=0.95,
                  ext_bs=32, eval_bs=32),
}
MAX_LEN = 128
FT_EPOCHS, FT_PATIENCE = 5, 2
LR_HEAD, WD, WARMUP_FRAC = 1e-4, 0.01, 0.10
LR_C_GRID = [0.1, 1.0, 10.0]
MLP_PROBE_EPOCHS, MLP_PATIENCE = 20, 3

IEM_CLASSES = ['happy', 'sad', 'neutral', 'angry', 'excited', 'frustrated']
MELD_CLASSES = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
IEM_LABEL_MAP = {
    'neutral': 'neutral', 'anger': 'angry', 'frustration': 'frustrated',
    'sadness': 'sad', 'happiness': 'happy', 'excited': 'excited',
}
FOCUS_PAIRS = {
    'iemocap': [('happy', 'excited'), ('excited', 'happy'),
                ('frustrated', 'angry'), ('angry', 'frustrated'),
                ('frustrated', 'neutral'), ('neutral', 'frustrated')],
    'meld':    [('joy', 'neutral'), ('neutral', 'joy'),
                ('sadness', 'neutral'), ('neutral', 'sadness'),
                ('anger', 'neutral'), ('neutral', 'anger')],
}
DATASETS = {'iemocap': IEM_CLASSES, 'meld': MELD_CLASSES}

# ---------------- data loaders (self-contained, same as phase1/3) ----------------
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
    raise SystemExit('IEMOCAP tar not found — mount Drive or place tar in /content')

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
            f'{name}.csv suspiciously small — truncated download?'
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

LOADERS = {'iemocap': load_iemocap, 'meld': load_meld}

# ---------------- shared model pieces ----------------
class EmodDataset(Dataset):
    def __init__(self, texts, tok, max_len=MAX_LEN):
        self.enc = tok(list(texts), truncation=True, max_length=max_len)
        self.n = len(texts)
    def __len__(self): return self.n
    def __getitem__(self, i):
        return dict(input_ids=self.enc['input_ids'][i],
                    attention_mask=self.enc['attention_mask'][i])

def collate_ids(batch, pad_id):
    L = max(len(b['input_ids']) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    msk = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b['input_ids'])] = torch.tensor(b['input_ids'])
        msk[i, :len(b['attention_mask'])] = torch.tensor(b['attention_mask'])
    return ids, msk

def make_head(D, ncls):
    return nn.Sequential(
        nn.Linear(D, 256), nn.LayerNorm(256), nn.GELU(),
        nn.Dropout(0.3), nn.Linear(256, ncls))

def mean_pool(h, mask):
    m = mask.unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)

class FTModel(nn.Module):
    """final_layer & truncated_mid_upper: pooled last_hidden_state -> shared head."""
    def __init__(self, model_name, ncls):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name,
                                                 attn_implementation='sdpa')
        self.head = make_head(self.encoder.config.hidden_size, ncls)
    def forward(self, ids, mask):
        out = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.head(mean_pool(out, mask))

class WLPModel(nn.Module):
    """weighted_layer_pooling: softmax mix over every-3rd layer embeddings."""
    def __init__(self, model_name, ncls, sel_layers):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name,
                                                 attn_implementation='sdpa')
        D = self.encoder.config.hidden_size
        self.sel = list(sel_layers)
        self.mix_ln = nn.LayerNorm(D)
        self.w = nn.Parameter(torch.zeros(len(self.sel)))
        self.gamma = nn.Parameter(torch.ones(1))
        self.head = make_head(D, ncls)
    def forward(self, ids, mask):
        hs = self.encoder(input_ids=ids, attention_mask=mask,
                          output_hidden_states=True).hidden_states
        pooled = torch.stack([mean_pool(hs[k].float(), mask) for k in self.sel], 1)
        pooled = self.mix_ln(pooled)
        a = torch.softmax(self.w, 0).view(1, -1, 1)
        hmix = self.gamma * (pooled * a).sum(1)
        return self.head(hmix)
    def layer_weights(self):
        return torch.softmax(self.w.detach().float().cpu(), 0).numpy()

def head_params(model):
    ps = list(model.head.parameters())
    if isinstance(model, WLPModel):
        ps += list(model.mix_ln.parameters()) + [model.w, model.gamma]
    return ps

def find_layer_list(model, max_depth=5):
    """Locate the transformer-layer ModuleList inside an AutoModel.
    Robust to transformers v4/v5 internal renames (layer/layers/nesting).
    Returns (parent_module, attr_name, ModuleList)."""
    seen = set()
    def walk(mod, depth):
        if depth > max_depth or id(mod) in seen:
            return None
        seen.add(id(mod))
        for attr in ('layer', 'layers'):
            m = getattr(mod, attr, None)
            if (isinstance(m, torch.nn.ModuleList) and len(m)
                    and 'Layer' in type(m[0]).__name__):
                return mod, attr, m
        for ch in mod.children():
            r = walk(ch, depth + 1)
            if r is not None:
                return r
        return None
    r = walk(model, 0)
    if r is None:
        raise AttributeError('could not locate transformer layer ModuleList')
    return r

def build_optimizer(model, lr_enc, llrd):
    enc = model.encoder
    hp = head_params(model)
    if llrd:
        _, _, layers = find_layer_list(enc)
        L = len(layers)
        groups = []
        emb_mod = getattr(enc, 'embeddings', None)
        if emb_mod is not None:
            groups.append({'params': list(emb_mod.parameters()),
                           'lr': lr_enc * (llrd ** L)})
        for i, layer in enumerate(layers):
            groups.append({'params': list(layer.parameters()),
                           'lr': lr_enc * (llrd ** (L - 1 - i))})
        used = {id(p) for g in groups for p in g['params']}
        rest = [p for p in enc.parameters() if id(p) not in used]
        if rest:
            groups.append({'params': rest, 'lr': lr_enc})
    else:
        groups = [{'params': list(enc.parameters()), 'lr': lr_enc}]
    groups.append({'params': hp, 'lr': LR_HEAD})
    return torch.optim.AdamW(groups, weight_decay=WD)

# ---------------- Part 1: frozen extraction + probes ----------------
def extract_embeddings(hf_name, spec, all_texts, tok, splits, y, ids_list, out_dir):
    """Single pass; stores mean-pooled fp16 embeddings for ALL transformer layers."""
    npz_path = out_dir / 'embs.npz'
    if npz_path.exists():
        print(f'  reusing {npz_path}', flush=True)
        return npz_path
    model = AutoModel.from_pretrained(hf_name, output_hidden_states=True,
                                      attn_implementation='sdpa').to(DEVICE).eval()
    L, D, N = spec['n_layers'], spec['dim'], len(all_texts)
    store = np.zeros((L, N, D), dtype=np.float16)   # store[k-1] = hidden_states[k]
    ds = EmodDataset(all_texts, tok)
    pad_id = tok.pad_token_id
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, N, spec['ext_bs']):
            j = min(i + spec['ext_bs'], N)
            ids, msk = collate_ids([ds[t] for t in range(i, j)], pad_id)
            ids, msk = ids.to(DEVICE), msk.to(DEVICE)
            with torch.autocast('cuda', dtype=torch.float16, enabled=(DEVICE == 'cuda')):
                hs = model(input_ids=ids, attention_mask=msk,
                           output_hidden_states=True).hidden_states
            for k in range(1, L + 1):
                p = mean_pool(hs[k].float(), msk)
                store[k - 1, i:j] = p.half().cpu().numpy()
            if (i // spec['ext_bs']) % 50 == 0:
                print(f'    ext {j}/{N} ({(time.time()-t0)/60:.1f}min)', flush=True)
    del model; gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    arrays = {f'L{k:02d}': store[k - 1] for k in range(1, L + 1)}
    arrays['split'] = splits.astype(np.int64)
    arrays['y'] = y.astype(np.int64)
    arrays['wc'] = np.array([len(str(t).split()) for t in all_texts], dtype=np.int64)
    arrays['ids'] = np.array(ids_list)
    np.savez(npz_path, **arrays)
    log(f'  saved {npz_path} ({npz_path.stat().st_size/1e6:.0f} MB, '
        f'{(time.time()-t0)/60:.1f}min)')
    persist(npz_path)
    return npz_path

def band_feature(z, bands, L, D, N):
    """Mean-pool each band range of layers, concatenate -> [N, len(bands)*D]."""
    acc = [np.zeros((N, D), np.float32) for _ in bands]
    cnt = [0] * len(bands)
    for k in range(1, L + 1):
        arr = z[f'L{k:02d}'].astype(np.float32)
        for bi, (lo, hi) in enumerate(bands):
            if lo <= k <= hi:
                acc[bi] += arr; cnt[bi] += 1
        del arr
    return np.concatenate([acc[i] / cnt[i] for i in range(len(bands))], axis=1)

def range_feature(z, lo, hi, N, D):
    acc = np.zeros((N, D), np.float32); c = 0
    for k in range(lo, hi + 1):
        acc += z[f'L{k:02d}'].astype(np.float32); c += 1
    return acc / c

def get_feature(z, fname, spec, N):
    L, D = spec['n_layers'], spec['dim']
    if fname.startswith('L'):
        return z[fname].astype(np.float32)
    if fname == 'band_concat':
        return band_feature(z, spec['bands'], L, D, N)
    if fname == 'mid_band':
        return range_feature(z, spec['mid_band'][0], spec['mid_band'][1], N, D)
    raise ValueError(fname)

def feature_names(spec):
    names = [f'L{k:02d}' for k in spec['probe_layers']]
    names += ['band_concat', 'mid_band']
    return names

def kbest_from_csv(mdir, spec):
    """Recompute k_best from a previously saved part1_probe_results.csv —
    same rule as the in-memory path (mean val_wF1 across probes, non-final
    probe layers only). Returns None if the csv is absent/incomplete."""
    p = mdir / 'part1_probe_results.csv'
    if not p.exists():
        return None
    df = pd.read_csv(p)
    final_k = spec['n_layers']
    cand = []
    for fname in [f'L{k:02d}' for k in spec['probe_layers']]:
        k = int(fname[1:])
        if k == final_k:
            continue
        sub = df[df.feature == fname]
        if len(sub) >= 2:
            cand.append((float(sub.val_wf1.mean()), k))
    return max(cand)[1] if cand else None

def perclass_f1(y_true, y_pred, ncls):
    f1 = f1_score(y_true, y_pred, average=None, labels=list(range(ncls)),
                  zero_division=0)
    return f1

def lengthbin_stats(y_true, y_pred, wc, te_mask):
    out = {}
    wct = wc[te_mask]
    bins = {'short_1-5': wct <= 5, 'med_6-15': (wct > 5) & (wct <= 15),
            'long_16+': wct > 15}
    yt, yp = y_true[te_mask], y_pred[te_mask]
    for bn, bm in bins.items():
        if bm.sum() > 0:
            out[bn] = (f1_score(yt[bm], yp[bm], average='weighted'), int(bm.sum()))
    return out

def lr_probe(Xs, y, splits, ncls, tag):
    tr_m, va_m, te_m = splits == 0, splits == 1, splits == 2
    best = None
    for C in LR_C_GRID:
        clf = LogisticRegression(C=C, max_iter=1000)
        clf.fit(Xs[tr_m], y[tr_m])
        wv = f1_score(y[va_m], clf.predict(Xs[va_m]), average='weighted')
        if best is None or wv > best[0]:
            best = (wv, C, clf)
    wv, C, clf = best
    pt = clf.predict(Xs[te_m])
    yt = y[te_m]
    return dict(val_wf1=wv, C=C,
                acc=accuracy_score(yt, pt),
                wf1=f1_score(yt, pt, average='weighted'),
                macroF1=f1_score(yt, pt, average='macro'),
                perclass=perclass_f1(yt, pt, ncls), pred=pt)

def mlp_probe(Xs, y, splits, ncls, tag, device=DEVICE):
    tr_m, va_m, te_m = splits == 0, splits == 1, splits == 2
    Xt = torch.tensor(Xs, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.long, device=device)
    tr_i = torch.tensor(np.where(tr_m)[0], device=device)
    va_i = torch.tensor(np.where(va_m)[0], device=device)
    te_i = torch.tensor(np.where(te_m)[0], device=device)
    D = Xs.shape[1]
    model = nn.Sequential(
        nn.Linear(D, 256), nn.LayerNorm(256), nn.GELU(),
        nn.Dropout(0.3), nn.Linear(256, ncls)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    bs = 512
    best_w, best_state, bad = -1.0, None, 0
    for ep in range(MLP_PROBE_EPOCHS):
        model.train()
        perm = tr_i[torch.randperm(len(tr_i), device=device)]
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = ce(model(Xt[idx]), yt[idx])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xt[va_i]).argmax(1).cpu().numpy()
        wv = f1_score(y[va_m], pv, average='weighted')
        if wv > best_w:
            best_w, bad = wv, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= MLP_PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pt = model(Xt[te_i]).argmax(1).cpu().numpy()
    yte_np = y[te_m]
    acc_ = accuracy_score(yte_np, pt)
    wf1_ = f1_score(yte_np, pt, average='weighted')
    mf1_ = f1_score(yte_np, pt, average='macro')
    pc_ = perclass_f1(yte_np, pt, ncls)
    del model, Xt, yt, opt, tr_i, va_i, te_i
    if device == 'cuda':
        torch.cuda.empty_cache()
    return dict(val_wf1=best_w, C=None, acc=acc_, wf1=wf1_, macroF1=mf1_,
                perclass=pc_, pred=pt)

# ---------------- Part 2: fine-tuning ----------------
def make_ft_loader(tr, tok, l2i, bs):
    pad_id = tok.pad_token_id
    ds = EmodDataset(tr.text.tolist(), tok)
    ys = tr.true_label.map(l2i).values
    class DS2(Dataset):
        def __len__(self): return len(ds)
        def __getitem__(self, i):
            b = ds[i]; b['label'] = int(ys[i]); return b
    def cf(batch):
        ids, msk = collate_ids(batch, pad_id)
        return ids, msk, torch.tensor([b['label'] for b in batch], dtype=torch.long)
    return DataLoader(DS2(), batch_size=bs, shuffle=True,
                      num_workers=2, collate_fn=cf, drop_last=False)

@torch.no_grad()
def predict_probs(model, tok, df, classes, l2i, bs):
    model.eval()
    pad_id = tok.pad_token_id
    ds = EmodDataset(df.text.tolist(), tok)
    ys = df.true_label.map(l2i).values
    probs, vp = [], []
    for i in range(0, len(ds), bs):
        batch = [ds[j] for j in range(i, min(i + bs, len(ds)))]
        ids, msk = collate_ids(batch, pad_id)
        ids, msk = ids.to(DEVICE), msk.to(DEVICE)
        with torch.autocast('cuda', dtype=torch.float16, enabled=(DEVICE == 'cuda')):
            logits = model(ids, msk)
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    P = np.concatenate(probs)
    order = np.argsort(-P, axis=1)
    out = pd.DataFrame({'utterance_id': df.utterance_id.values,
                        'text': df.text.values,
                        'true_label': df.true_label.values,
                        'pred_label': [classes[i] for i in P.argmax(1)],
                        'is_correct': (P.argmax(1) == ys),
                        'margin': P[np.arange(len(P)), order[:, 0]] -
                                  P[np.arange(len(P)), order[:, 1]]})
    for ci, c in enumerate(classes):
        out[f'p_{c}'] = P[:, ci]
    return out

def train_finetune(tr, va, te, classes, tag, model_key, variant, k_best):
    spec = MODELS[model_key]
    l2i = {c: i for i, c in enumerate(classes)}
    ncls = len(classes)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if DEVICE == 'cuda':
        torch.cuda.manual_seed_all(SEED)

    tok = AutoTokenizer.from_pretrained(spec['hf'])
    if variant == 'weighted_layer_pooling':
        model = WLPModel(spec['hf'], ncls, spec['sel_wlp']).to(DEVICE)
    else:
        model = FTModel(spec['hf'], ncls).to(DEVICE)
        if variant == 'truncated_mid_upper':
            k = k_best or spec['default_k']
            parent, attr, layers = find_layer_list(model.encoder)
            setattr(parent, attr, layers[:k])
            try:
                model.encoder.config.num_hidden_layers = k
            except Exception:
                pass
            print(f'  [{tag}/{model_key}/{variant}] truncated to {k} layers', flush=True)
    if spec['llrd'] and DEVICE == 'cuda':
        enc = model.encoder
        gc_meth = None
        for name in ('gradient_checkpointing_enable', 'set_gradient_checkpointing'):
            gc_meth = getattr(enc, name, None)
            if gc_meth is not None:
                break
        if gc_meth is not None:
            try:
                gc_meth(gradient_checkpointing_kwargs={'use_reentrant': False})
            except TypeError:
                try:
                    gc_meth()
                except TypeError:
                    gc_meth(True)
            print(f'  [{tag}/{model_key}/{variant}] grad checkpointing ON', flush=True)
        else:
            print(f'  [{tag}/{model_key}/{variant}] WARNING: no grad-checkpointing API on encoder', flush=True)

    opt = build_optimizer(model, spec['lr_enc'], spec['llrd'])
    loader = make_ft_loader(tr, tok, l2i, spec['ft_bs'])
    opt_steps = (len(loader) + spec['ft_accum'] - 1) // spec['ft_accum']
    total_steps = FT_EPOCHS * opt_steps
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP_FRAC * total_steps),
                                            total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE == 'cuda'))
    ce = nn.CrossEntropyLoss()

    yva = va.true_label.map(l2i).values
    best_wf1, best_state, bad = -1.0, None, 0
    t0 = time.time()
    if DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, FT_EPOCHS + 1):
        model.train(); tot, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (ids, msk, yb) in enumerate(loader):
            ids, msk, yb = ids.to(DEVICE), msk.to(DEVICE), yb.to(DEVICE)
            with torch.autocast('cuda', dtype=torch.float16,
                                enabled=(DEVICE == 'cuda')):
                loss = ce(model(ids, msk), yb) / spec['ft_accum']
            scaler.scale(loss).backward()
            if (step + 1) % spec['ft_accum'] == 0 or (step + 1) == len(loader):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            tot += loss.item() * spec['ft_accum']; nb += 1
        pv = predict_probs(model, tok, va, classes, l2i, spec['eval_bs'])
        vw = f1_score(yva, pv.pred_label.map(l2i).values, average='weighted')
        print(f'  [{tag}/{model_key}/{variant}] ep{ep}/{FT_EPOCHS} '
              f'loss={tot/max(nb,1):.4f} val_wF1={vw:.4f} '
              f'({(time.time()-t0)/60:.1f}min)', flush=True)
        if vw > best_wf1:
            best_wf1, bad = vw, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= FT_PATIENCE:
                print(f'  [{tag}/{model_key}/{variant}] early stop ep{ep}',
                      flush=True)
                break
    train_sec = time.time() - t0
    peak_gb = (torch.cuda.max_memory_allocated() / 2**30
               if DEVICE == 'cuda' else 0.0)
    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    pv_val = predict_probs(model, tok, va, classes, l2i, spec['eval_bs'])
    pv_te = predict_probs(model, tok, te, classes, l2i, spec['eval_bs'])
    yte = te.true_label.values; ypr = pv_te.pred_label.values
    met = dict(acc=accuracy_score(yte, ypr),
               wf1=f1_score(yte, ypr, average='weighted'),
               macroF1=f1_score(yte, ypr, average='macro'),
               val_wf1=best_wf1)
    extra = {}
    if variant == 'weighted_layer_pooling':
        w = model.layer_weights()
        extra['wlp_weights'] = {str(k): round(float(wi), 4)
                                for k, wi in zip(model.sel, w)}
        print(f'  [{tag}/{model_key}/{variant}] learned layer weights: '
              + ', '.join(f'L{k}={wi:.3f}' for k, wi in zip(model.sel, w)),
              flush=True)
    del model, opt, sched, loader
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return met, train_sec, peak_gb, extra, pv_val, pv_te

def plot_depth_curves(tag):
    """wF1 & macroF1 vs normalized depth — reads ALL model CSVs on disk, so it
    produces the combined figure whenever both backbones' part1 data exist
    (called again in part3 for split-instance runs)."""
    files = sorted((LA / tag).glob('*/part1_probe_results.csv'))
    if not files:
        return
    dres = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric in zip(axes, ['wf1', 'macroF1']):
        for mk in sorted(dres.model.unique()):
            spec = MODELS[mk]
            for probe, ls in [('lr', '-'), ('mlp', '--')]:
                sub = dres[(dres.model == mk) & (dres.probe == probe)]
                sub = sub[sub.feature.str.match(r'L\d\d')].copy()
                if sub.empty:
                    continue
                sub['depth'] = sub.feature.str[1:].astype(int) / spec['n_layers']
                sub = sub.sort_values('depth')
                ax.plot(sub.depth, sub[metric], ls, marker='o',
                        label=f'{mk}-{probe}')
        ax.set_xlabel('normalized depth k/L'); ax.set_ylabel(f'Test {metric}')
        ax.set_title(f'{tag}: {metric} vs depth'); ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fp = LA / tag / 'part1_depth_curves.png'
    fig.savefig(fp, dpi=150)
    plt.close(fig)
    persist(fp)

# ---------------- run ----------------
print('=' * 72, flush=True)
print('PHASE 4 — Layer-Wise Depth Analysis & Weighted Layer Pooling', flush=True)
print(f'mode={P4_MODE} models={P4_MODELS} datasets={P4_DATASETS}', flush=True)
print('=' * 72, flush=True)

KBEST = {}          # (ds, model) -> k
RUNS = []           # fine-tune run records
PART1_ROWS = []     # probe result rows

# ---------- PART 1 ----------
if P4_MODE in ('all', 'part1'):
    log('########## PART 1: frozen layer-wise sweep ##########')
    tok_by_model = {}
    for tag in P4_DATASETS:
        classes = DATASETS[tag]
        tr, va, te = LOADERS[tag]()
        log(f'[{tag}] splits ready: train={len(tr)} val={len(va)} test={len(te)}')
        all_df = pd.concat([tr, va, te], ignore_index=True)
        splits = np.array([0] * len(tr) + [1] * len(va) + [2] * len(te))
        l2i = {c: i for i, c in enumerate(classes)}
        y = all_df.true_label.map(l2i).values
        ids_list = all_df.utterance_id.tolist()
        wc = np.array([len(t.split()) for t in all_df.text])
        texts = all_df.text.tolist()
        (LA / tag).mkdir(parents=True, exist_ok=True)
        (LA / tag / 'classes.json').write_text(json.dumps(classes))
        te_mask = splits == 2
        yt_te = y[te_mask]; wc_te = wc[te_mask]

        for mk in P4_MODELS:
            spec = MODELS[mk]
            mdir = LA / tag / mk
            mdir.mkdir(parents=True, exist_ok=True)
            if (mdir / 'part1_probe_results.csv').exists():
                log(f'  [{tag}/{mk}] part1 results exist -> skipping '
                    '(crash-resume)')
                continue
            if mk not in tok_by_model:
                tok_by_model[mk] = AutoTokenizer.from_pretrained(spec['hf'])
            tok = tok_by_model[mk]
            npz_path = extract_embeddings(spec['hf'], spec, texts, tok,
                                          splits, y, ids_list, mdir)
            z = np.load(npz_path)
            N = len(texts)
            rows, pc_rows, lb_rows = [], [], []
            val_scores = {}
            for fname in feature_names(spec):
                X = get_feature(z, fname, spec, N)
                mu = X[splits == 0].mean(0); sd = X[splits == 0].std(0) + 1e-6
                Xs = ((X - mu) / sd).astype(np.float32)
                del X
                for probe in ['lr', 'mlp']:
                    t0 = time.time()
                    if probe == 'lr':
                        r = lr_probe(Xs, y, splits, len(classes),
                                     f'{tag}/{mk}/{fname}')
                    else:
                        r = mlp_probe(Xs, y, splits, len(classes),
                                      f'{tag}/{mk}/{fname}')
                    pt = r.pop('pred'); pc = r.pop('perclass')
                    lb = lengthbin_stats(yt_te, pt, wc_te, np.ones(len(yt_te), bool))
                    rows.append(dict(dataset=tag, model=mk, feature=fname,
                                     probe=probe, val_wf1=round(r['val_wf1'], 4),
                                     C=r['C'], acc=round(r['acc'], 4),
                                     wf1=round(r['wf1'], 4),
                                     macroF1=round(r['macroF1'], 4),
                                     sec=round(time.time() - t0, 1)))
                    for ci, c in enumerate(classes):
                        pc_rows.append(dict(dataset=tag, model=mk, feature=fname,
                                            probe=probe, cls=c,
                                            f1=round(float(pc[ci]), 4)))
                    for bn, (w, n) in lb.items():
                        lb_rows.append(dict(dataset=tag, model=mk, feature=fname,
                                            probe=probe, bin=bn, wf1=round(w, 4),
                                            n=n))
                    val_scores[(fname, probe)] = r['val_wf1']
                    print(f'    [{tag}/{mk}] {fname:12s} {probe}: '
                          f'test wF1={r["wf1"]:.4f} acc={r["acc"]:.4f} '
                          f'macroF1={r["macroF1"]:.4f} val_wF1={r["val_wf1"]:.4f}',
                          flush=True)
                del Xs; gc.collect()
            # k_best: best NON-FINAL probe layer by mean val wF1 across probes
            final_k = spec['n_layers']
            cand = []
            for fname in [f'L{k:02d}' for k in spec['probe_layers']]:
                k = int(fname[1:])
                if k == final_k:
                    continue
                sc = np.mean([val_scores.get((fname, 'lr'), -1),
                              val_scores.get((fname, 'mlp'), -1)])
                cand.append((sc, k, fname))
            if cand:
                sc, k, fname = max(cand)
                KBEST[(tag, mk)] = k
                print(f'  [{tag}/{mk}] k_best={k} ({fname}, mean_val_wF1={sc:.4f}; '
                      f'default={spec["default_k"]})', flush=True)
            for fn, df_ in [('part1_probe_results.csv', pd.DataFrame(rows)),
                            ('part1_perclass_f1.csv', pd.DataFrame(pc_rows)),
                            ('part1_lengthbin.csv', pd.DataFrame(lb_rows))]:
                p = mdir / fn
                df_.to_csv(p, index=False)
                persist(p)
            log(f'  [{tag}/{mk}] part1 done — CSVs saved+mirrored')
            PART1_ROWS += rows
        del all_df, texts, y, splits, wc, ids_list; gc.collect()

    # ---- Part 1 aggregate outputs per dataset ----
    for tag in P4_DATASETS:
        plot_depth_curves(tag)
        classes = DATASETS[tag]
        # per-class F1 depth curves per model (lr & mlp panels)
        for mk in P4_MODELS:
            mdir = LA / tag / mk
            pcsv = mdir / 'part1_perclass_f1.csv'
            if not pcsv.exists():
                continue
            pcdf = pd.read_csv(pcsv)
            fig, axes = plt.subplots(1, 2, figsize=(15, 5))
            for ax, probe in zip(axes, ['lr', 'mlp']):
                sub = pcdf[(pcdf.model == mk) & (pcdf.probe == probe) &
                           (pcdf.feature.str.match(r'L\d\d'))].copy()
                sub['depth'] = sub.feature.str[1:].astype(int) / MODELS[mk]['n_layers']
                for c in classes:
                    s2 = sub[sub.cls == c].sort_values('depth')
                    ax.plot(s2.depth, s2.f1, marker='o', ms=3, label=c)
                ax.set_title(f'{tag}/{mk} per-class F1 ({probe})')
                ax.set_xlabel('normalized depth'); ax.set_ylabel('F1')
                ax.legend(fontsize=7); ax.grid(alpha=0.3)
            fig.tight_layout()
            fp = mdir / 'part1_perclass_depth.png'
            fig.savefig(fp, dpi=150)
            plt.close(fig)
            persist(fp)
            # length-bin wF1 per layer
            lbdf = pd.read_csv(mdir / 'part1_lengthbin.csv')
            lbdf = lbdf[lbdf.feature.str.match(r'L\d\d')].copy()
            lbdf['depth'] = lbdf.feature.str[1:].astype(int) / MODELS[mk]['n_layers']
            bins = sorted(lbdf['bin'].unique())
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            for ax, probe in zip(axes, ['lr', 'mlp']):
                for bn in bins:
                    s2 = lbdf[(lbdf.probe == probe) & (lbdf['bin'] == bn)]
                    s2 = s2.sort_values('depth')
                    ax.plot(s2.depth, s2.wf1, marker='o', ms=3, label=bn)
                ax.set_title(f'{tag}/{mk} wF1 by length bin ({probe})')
                ax.set_xlabel('normalized depth'); ax.set_ylabel('wF1')
                ax.legend(fontsize=7); ax.grid(alpha=0.3)
            fig.tight_layout()
            fp = mdir / 'part1_lengthbin_depth.png'
            fig.savefig(fp, dpi=150)
            plt.close(fig)
            persist(fp)
    # persist kbest
    for (tag, mk), k in KBEST.items():
        p = LA / tag / mk / 'kbest.json'
        p.write_text(json.dumps({'k_best': k}))
        persist(p)

# ---------- PART 2 ----------
if P4_MODE in ('all', 'part2'):
    log('########## PART 2: fine-tuning comparison ##########')
    for tag in P4_DATASETS:
        classes = DATASETS[tag]
        tr, va, te = LOADERS[tag]()
        log(f'[{tag}] splits ready for fine-tuning')
        for mk in P4_MODELS:
            spec = MODELS[mk]
            mdir = LA / tag / mk
            mdir.mkdir(parents=True, exist_ok=True)
            runs_csv = mdir / 'part2_runs.csv'   # per dataset+model: parallel-safe
            kf = mdir / 'kbest.json'
            k_best = (json.loads(kf.read_text())['k_best'] if kf.exists()
                      else kbest_from_csv(mdir, spec))
            if k_best is None:
                print(f'  [{tag}/{mk}] no kbest.json -> default k={spec["default_k"]}',
                      flush=True)
            for variant in ['final_layer', 'truncated_mid_upper',
                            'weighted_layer_pooling']:
                if (mdir / f'preds_{variant}_test.csv').exists():
                    log(f'  [{tag}/{mk}/{variant}] preds exist -> skipping '
                        '(crash-resume)')
                    continue
                print(f'\n--- [{tag}/{mk}/{variant}] ---', flush=True)
                met, tsec, peak, extra, pv_val, pv_te = train_finetune(
                    tr, va, te, classes, tag, mk, variant, k_best)
                for split_name, pv in [('val', pv_val), ('test', pv_te)]:
                    p = mdir / f'preds_{variant}_{split_name}.csv'
                    pv.to_csv(p, index=False)
                    persist(p)
                k_used = (k_best or spec['default_k']
                          if variant == 'truncated_mid_upper' else '')
                rec = dict(dataset=tag, model=mk, variant=variant,
                           acc=round(met['acc'], 4), wf1=round(met['wf1'], 4),
                           macroF1=round(met['macroF1'], 4),
                           val_wf1=round(met['val_wf1'], 4),
                           train_min=round(tsec / 60, 1),
                           peak_gb=round(peak, 2), k_used=k_used)
                for kk, vv in extra.get('wlp_weights', {}).items():
                    rec[f'w_{kk}'] = vv
                RUNS.append(rec)
                # incremental runs csv — survives a mid-run crash
                rdf_new = (pd.concat([pd.read_csv(runs_csv),
                                      pd.DataFrame([rec])], ignore_index=True)
                           if runs_csv.exists() else pd.DataFrame([rec]))
                rdf_new.to_csv(runs_csv, index=False)
                persist(runs_csv)
                print(f'  -> TEST acc={met["acc"]:.4f} wF1={met["wf1"]:.4f} '
                      f'macroF1={met["macroF1"]:.4f} | {tsec/60:.1f}min '
                      f'peak={peak:.1f}GB', flush=True)
                del pv_val, pv_te, met, extra; gc.collect()
        del tr, va, te; gc.collect()

# ---------- PART 3 ----------
if P4_MODE in ('all', 'part3'):
    log('########## PART 3: cross-variant analysis ##########')
    # regenerate combined depth-curve figures from whatever part1 CSVs exist
    # (covers split-instance runs where both models' data arrive via mirror)
    for tag in P4_DATASETS:
        plot_depth_curves(tag)
    # per-model runs csvs are the persisted source of truth (parallel-safe);
    # fall back to in-memory RUNS only if no csvs exist yet
    rfiles = sorted(LA.glob('*/*/part2_runs.csv'))
    legacy = LA / 'part2_runs.csv'
    if legacy.exists():
        rfiles.append(legacy)
    if rfiles:
        RUNS = pd.concat([pd.read_csv(f) for f in rfiles],
                         ignore_index=True).to_dict('records')
    rdf = pd.DataFrame(RUNS)
    if rdf.empty:
        print('No fine-tune runs found — run part2 first.', flush=True)
    else:
        summ = rdf[['dataset', 'model', 'variant', 'acc', 'wf1', 'macroF1',
                    'val_wf1', 'train_min', 'peak_gb', 'k_used']].copy()
        print('\n===== Fine-tune summary (test) =====')
        print(summ.to_string(index=False))
        p = LA / 'part3_summary.csv'
        summ.to_csv(p, index=False)
        persist(p)

        # per-dataset summary figure
        for tag in P4_DATASETS:
            sub = rdf[rdf.dataset == tag]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(10, 5))
            piv = sub.pivot_table(index='variant', columns='model',
                                  values='wf1')
            piv.plot(kind='bar', ax=ax)
            ax.set_ylabel('Test wF1'); ax.set_title(f'{tag}: wF1 by variant/model')
            ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8)
            fig.tight_layout()
            fp = LA / tag / 'part3_wf1_summary.png'
            fig.savefig(fp, dpi=150)
            plt.close(fig)
            persist(fp)

        # learned WLP layer-weight bar plots
        wcols = [c for c in rdf.columns if c.startswith('w_') and c != 'w_']
        if wcols:
            wrows = []
            for _, r in rdf[rdf.variant == 'weighted_layer_pooling'].iterrows():
                for c in wcols:
                    if pd.notna(r.get(c)):
                        wrows.append(dict(dataset=r['dataset'], model=r['model'],
                                          layer=int(c.split('_')[1]), weight=r[c]))
            if wrows:
                wdf = pd.DataFrame(wrows)
                wp = LA / 'part3_wlp_weights.csv'
                wdf.to_csv(wp, index=False)
                persist(wp)
                for (tag, mk), g in wdf.groupby(['dataset', 'model']):
                    g = g.sort_values('layer')
                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.bar([f'L{l}' for l in g.layer], g.weight)
                    ax.set_title(f'{tag}/{mk} WLP learned layer weights')
                    ax.set_ylabel('softmax weight'); ax.grid(alpha=0.3, axis='y')
                    fig.tight_layout()
                    fp = LA / tag / mk / 'part3_wlp_weights.png'
                    fig.savefig(fp, dpi=150)
                    plt.close(fig)
                    persist(fp)

        # ---- confusion-pair fix check ----
        print('\n===== Confusion-pair transitions (test, vs final_layer) =====')
        crows = []
        for tag in P4_DATASETS:
            classes = DATASETS[tag]
            for mk in ['base', 'large']:
                mdir = LA / tag / mk
                fbase = mdir / 'preds_final_layer_test.csv'
                if not fbase.exists():
                    continue
                base = pd.read_csv(fbase)
                for variant in ['truncated_mid_upper', 'weighted_layer_pooling']:
                    fv = mdir / f'preds_{variant}_test.csv'
                    if not fv.exists():
                        continue
                    alt = pd.read_csv(fv)
                    for a, b in FOCUS_PAIRS[tag]:
                        nb = int(((base.true_label == a) &
                                  (base.pred_label == b)).sum())
                        nv = int(((alt.true_label == a) &
                                  (alt.pred_label == b)).sum())
                        crows.append(dict(dataset=tag, model=mk, variant=variant,
                                          pair=f'{a}->{b}', n_baseline=nb,
                                          n_variant=nv, delta=nv - nb))
                        print(f'  {tag}/{mk}/{variant:24s} {a}->{b}: '
                              f'{nb} -> {nv} (delta {nv-nb:+d})', flush=True)
        if crows:
            cp = LA / 'part3_confusion_deltas.csv'
            pd.DataFrame(crows).to_csv(cp, index=False)
            persist(cp)

        # ---- ensembles ----
        print('\n===== Ensembles (prob averaging, alpha tuned on val) =====')
        erows = []

        def load_probs(mdir, variant, split):
            p = mdir / f'preds_{variant}_{split}.csv'
            if not p.exists():
                return None
            df = pd.read_csv(p)
            pcols = [c for c in df.columns if c.startswith('p_')]
            df = df.set_index('utterance_id')
            return df[pcols], df['true_label']

        def prob_matrix(bundle, classes, ids):
            P, y = bundle
            pcols = [f'p_{c}' for c in classes]
            P = P.reindex(ids)[pcols].values
            return P

        def eval_ens(P1v, P2v, yv, P1t, P2t, yt, alphas=np.arange(0, 1.01, 0.1)):
            best_a, best_w = 0.5, -1
            for a in alphas:
                pv = (a * P1v + (1 - a) * P2v).argmax(1)
                w = f1_score(yv, pv, average='weighted')
                if w > best_w:
                    best_w, best_a = w, a
            pt = (best_a * P1t + (1 - best_a) * P2t).argmax(1)
            return best_a, best_w, f1_score(yt, pt, average='weighted'), \
                accuracy_score(yt, pt), f1_score(yt, pt, average='macro')

        for tag in P4_DATASETS:
            classes = DATASETS[tag]
            l2i = {c: i for i, c in enumerate(classes)}
            # (a) within-backbone: final_layer + truncated_mid_upper
            for mk in ['base', 'large']:
                mdir = LA / tag / mk
                bv = load_probs(mdir, 'final_layer', 'val')
                bt = load_probs(mdir, 'final_layer', 'test')
                tv = load_probs(mdir, 'truncated_mid_upper', 'val')
                tt = load_probs(mdir, 'truncated_mid_upper', 'test')
                if not all([bv, bt, tv, tt]):
                    continue
                ids_v = bv[0].index; ids_t = bt[0].index
                yv = bv[1].map(l2i).values; yt = bt[1].map(l2i).values
                a, wv, wt, ac, mf = eval_ens(
                    prob_matrix(bv, classes, ids_v), prob_matrix(tv, classes, ids_v), yv,
                    prob_matrix(bt, classes, ids_t), prob_matrix(tt, classes, ids_t), yt)
                erows.append(dict(dataset=tag, ensemble=f'{mk}:final+trunc',
                                  alpha=round(a, 2), val_wf1=round(wv, 4),
                                  test_acc=round(ac, 4), test_wf1=round(wt, 4),
                                  test_macroF1=round(mf, 4)))
                print(f'  {tag} {mk} final+trunc      a={a:.1f} '
                      f'val_wF1={wv:.4f} -> test wF1={wt:.4f} acc={ac:.4f}', flush=True)
                # 3-way equal average
                wv3 = load_probs(mdir, 'weighted_layer_pooling', 'val')
                wt3 = load_probs(mdir, 'weighted_layer_pooling', 'test')
                if wv3 and wt3:
                    ids_v3 = wv3[0].index
                    Pv = (prob_matrix(bv, classes, ids_v) +
                          prob_matrix(tv, classes, ids_v) +
                          prob_matrix(wv3, classes, ids_v3)) / 3
                    Pt = (prob_matrix(bt, classes, ids_t) +
                          prob_matrix(tt, classes, ids_t) +
                          prob_matrix(wt3, classes, ids_t)) / 3
                    pv3 = Pv.argmax(1); pt3 = Pt.argmax(1)
                    erows.append(dict(dataset=tag,
                                      ensemble=f'{mk}:final+trunc+wlp(equal)',
                                      alpha=np.nan,
                                      val_wf1=round(f1_score(yv, pv3, average='weighted'), 4),
                                      test_acc=round(accuracy_score(yt, pt3), 4),
                                      test_wf1=round(f1_score(yt, pt3, average='weighted'), 4),
                                      test_macroF1=round(f1_score(yt, pt3, average='macro'), 4)))
                    print(f'  {tag} {mk} 3-way equal     val_wF1='
                          f'{f1_score(yv, pv3, average="weighted"):.4f} -> test wF1='
                          f'{f1_score(yt, pt3, average="weighted"):.4f}', flush=True)
            # (b) cross-backbone: base WLP + large WLP (guarded by file existence)
            bv = load_probs(LA / tag / 'base', 'weighted_layer_pooling', 'val')
            bt = load_probs(LA / tag / 'base', 'weighted_layer_pooling', 'test')
            lv = load_probs(LA / tag / 'large', 'weighted_layer_pooling', 'val')
            lt = load_probs(LA / tag / 'large', 'weighted_layer_pooling', 'test')
            if all([bv, bt, lv, lt]):
                ids_v = bv[0].index; ids_t = bt[0].index
                yv = bv[1].map(l2i).values; yt = bt[1].map(l2i).values
                a, wv, wt, ac, mf = eval_ens(
                    prob_matrix(bv, classes, ids_v), prob_matrix(lv, classes, ids_v), yv,
                    prob_matrix(bt, classes, ids_t), prob_matrix(lt, classes, ids_t), yt)
                erows.append(dict(dataset=tag, ensemble='baseWLP+largeWLP',
                                  alpha=round(a, 2), val_wf1=round(wv, 4),
                                  test_acc=round(ac, 4), test_wf1=round(wt, 4),
                                  test_macroF1=round(mf, 4)))
                print(f'  {tag} baseWLP+largeWLP  a={a:.1f} '
                      f'val_wF1={wv:.4f} -> test wF1={wt:.4f} acc={ac:.4f}', flush=True)
        if erows:
            ep = LA / 'part3_ensembles.csv'
            pd.DataFrame(erows).to_csv(ep, index=False)
            persist(ep)

print('\n================ PHASE 4 COMPLETE ================', flush=True)
print(f'Artifacts under {LA}', flush=True)
