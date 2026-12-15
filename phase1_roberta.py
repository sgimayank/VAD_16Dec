#!/usr/bin/env python3
"""
phase1_roberta.py — Phase 1 text-only emotion benchmark, roberta-base ONLY.

Reconstruction of the original 3-model Phase 1 pipeline (spec preserved in
project history) restricted to roberta-base, producing every artifact that
phase2_vad.py consumes:

  outputs/<ds>/preds_roberta.csv          test preds (probs, margin, top1/2)
  outputs/<ds>/preds_roberta_val.csv      val  preds (same schema, best ckpt)
  outputs/<ds>/cross_model_analysis.csv   single-model version (phase2-compatible)
  outputs/<ds>/metrics_roberta.txt, cm_roberta.csv/.png, best_roberta.pt
  outputs/<ds>/{test,val}_utterances.pkl
  outputs/final_summary.csv

Colab :  !git clone --depth 1 https://github.com/sgimayank/VAD_16Dec.git /content/VAD_16Dec
         !python /content/VAD_16Dec/phase1_roberta.py
Local  :  python phase1_roberta.py            (needs GPU for reasonable speed)

Data sources (all automatic):
  IEMOCAP : iemocap_text_audio.tar.gz / iemocap_audio.tar.gz
            search order: /content -> mounted Drive DatabaseSource ->
            gdown public IDs -> R2 (env creds R2_ACCESS_KEY/R2_SECRET_KEY)
            labels: emotions.json (tae898/multimodal-datasets, train=S1-4 test=S5)
            transcripts: <SessionN>/dialog/transcriptions/*.txt
  MELD    : declare-lab/MELD GitHub raw CSVs (train/dev/test)
"""
import os, re, gc, json, random, zipfile, tarfile, shutil, warnings, sys, time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE, '|', torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', flush=True)

OUT = Path(os.environ.get('P1_OUT', '/content/outputs'))
for ds in ['iemocap', 'meld']:
    (OUT / ds).mkdir(parents=True, exist_ok=True)
print('Outputs ->', OUT, flush=True)

MODEL_NAME = 'roberta-base'
MAX_LEN = 128
BATCH = 16
ACCUM = 2
EPOCHS = 5
PATIENCE = 2
LR_ENC, LR_HEAD, WD = 2e-5, 1e-4, 0.01
WARMUP_FRAC = 0.10

IEM_CLASSES = ['happy', 'sad', 'neutral', 'angry', 'excited', 'frustrated']
MELD_CLASSES = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']

# emotions.json full-word label -> 6-class name (others dropped)
IEM_LABEL_MAP = {
    'neutral': 'neutral', 'anger': 'angry', 'frustration': 'frustrated',
    'sadness': 'sad', 'happiness': 'happy', 'excited': 'excited',
}

# ---------------- 1. IEMOCAP ----------------
IEM_TAR_CANDIDATES = [
    '/content/iemocap_text_audio.tar.gz',
    '/content/iemocap_audio.tar.gz',
]
IEM_DRIVE_IDS = [
    '1SEmJYIyRaowZ03x8X4uHcdBPYsAcjxhJ',   # primary: iemocap_text_audio.tar.gz
    '1Qa9sM7RTJxveBUmCygjb4TnAM39_xwV5',   # alternate
    '1s1S6phAeJfNdAwglV8TSSCIafdwIAY6m',   # alternate
]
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

def _try_drive_mount():
    """Last-resort mount — may require interactive auth; fails fast if not."""
    try:
        from google.colab import drive
        if Path('/content/drive/MyDrive').exists():
            return _drive_tar_candidates()
        print('attempting Google Drive mount (may need auth in notebook)...', flush=True)
        drive.mount('/content/drive')
    except Exception as e:
        print('drive mount skipped:', repr(e)[:120])
        return []
    return _drive_tar_candidates()

def _try_r2_download(dest):
    """R2 fallback — only if creds are in env (never hardcode secrets)."""
    ak = os.environ.get('R2_ACCESS_KEY') or os.environ.get('R2_ACCESS_KEY_ID')
    sk = os.environ.get('R2_SECRET_KEY') or os.environ.get('R2_SECRET_ACCESS_KEY')
    if not (ak and sk):
        return False
    try:
        import boto3
        from botocore.config import Config as BotoConfig
        acct = os.environ.get('R2_ACCOUNT_ID', '528b6a26667204a35fb8b881df51e605')
        s3 = boto3.client('s3',
                          endpoint_url=f'https://{acct}.r2.cloudflarestorage.com',
                          aws_access_key_id=ak, aws_secret_access_key=sk,
                          config=BotoConfig(signature_version='s3v4', region_name='auto'))
        print('downloading iemocap tar from R2...', flush=True)
        s3.download_file('ai-ml-files-1', 'iemocap_audio.tar.gz', str(dest))
        return True
    except Exception as e:
        print('R2 download failed:', e)
        return False

def get_iemocap_tar():
    for c in IEM_TAR_CANDIDATES:
        if Path(c).exists() and Path(c).stat().st_size > 1e9:
            print('using existing tar:', c, flush=True)
            return Path(c)
    # already-mounted Drive (no auth prompt)
    for c in _drive_tar_candidates():
        if c.exists() and c.stat().st_size > 1e9:
            print('using Drive tar:', c, flush=True)
            return c
    # public gdown IDs (no auth)
    dest = Path('/content/iemocap_text_audio.tar.gz')
    for fid in IEM_DRIVE_IDS:
        try:
            import gdown
            print(f'gdown {fid} ...', flush=True)
            gdown.download(id=fid, output=str(dest), quiet=True)
            if dest.exists() and dest.stat().st_size > 1e9:
                print('downloaded:', dest, flush=True)
                return dest
        except Exception as e:
            print(f'gdown {fid} failed: {e}')
    # interactive Drive mount (last resort before R2)
    for c in _try_drive_mount():
        if c.exists() and c.stat().st_size > 1e9:
            print('using Drive tar:', c, flush=True)
            return c
    if _try_r2_download(dest) and dest.exists():
        return dest
    raise SystemExit('IEMOCAP tar not found. Mount Drive (DatabaseSource/) or place '
                     'iemocap_text_audio.tar.gz in /content, then re-run.')

def extract_transcripts(tar_path):
    """Return {utterance_id: text} from <SessionN>/dialog/transcriptions/*.txt.
    Verified regex from exp1_lexical_vm_runner.py."""
    cache = Path('/content/iemocap_transcripts.json')
    if cache.exists():
        return json.load(open(cache))
    raw = Path('/content/iemocap_transcripts_txt')
    raw.mkdir(exist_ok=True)
    LINE = re.compile(r'^(\S+) \[[\d.]+-[\d.]+\]: (.*)$')
    trans = {}
    with tarfile.open(tar_path, 'r:gz') as tf:
        members = [m for m in tf if m.isfile() and m.name.endswith('.txt')
                   and '/dialog/' in m.name]
        print(f'extracting {len(members)} dialog .txt members...', flush=True)
        tf.extractall(raw, members=members, filter='data')
    nfiles = 0
    txt_files = []
    for root, _, files in os.walk(raw):
        for fn in sorted(files):
            if fn.endswith('.txt'):
                txt_files.append(os.path.join(root, fn))
    # transcriptions/ files first so they win key collisions
    txt_files.sort(key=lambda p: 0 if 'transcriptions' in p.lower() else 1)
    for path in txt_files:
        nfiles += 1
        for line in open(path, errors='ignore'):
            m = LINE.match(line.strip())
            if m and m.group(1) not in trans:
                trans[m.group(1)] = m.group(2).strip()
    print(f'parsed {len(trans)} transcript lines from {nfiles} files', flush=True)
    json.dump(trans, open(cache, 'w'))
    return trans

def load_iemocap():
    gj = Path('/content/emotions.json')
    if not gj.exists():
        print('downloading emotions.json...', flush=True)
        urllib.request.urlretrieve(EMOTIONS_JSON_URL, gj)
    data = json.load(open(gj))
    trans = extract_transcripts(get_iemocap_tar())

    rows = []
    for split_key in ['train', 'val', 'test']:
        for uid, emo in data.get(split_key, {}).items():
            lab = IEM_LABEL_MAP.get(emo)
            if lab is None:
                continue
            # emotions.json: train=S1-3, val=S4, test=S5 -> pool S1-4 as train-side
            side = 'test' if split_key == 'test' else 'trainval'
            rows.append(dict(utterance_id=uid, split_key=side,
                             text=trans.get(uid, ''), true_label=lab))
    df = pd.DataFrame(rows)
    print(f'IEMOCAP: {len(df)} utts | trainval={sum(df.split_key=="trainval")} '
          f'test={sum(df.split_key=="test")}', flush=True)
    pool = df[df.split_key == 'trainval'].drop(columns='split_key')
    te = df[df.split_key == 'test'].drop(columns='split_key')
    tr, va = train_test_split(pool, test_size=0.10, stratify=pool.true_label,
                              random_state=SEED)
    print(f'  -> train={len(tr)} val={len(va)} test={len(te)}', flush=True)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)

# ---------------- 2. MELD ----------------
MELD_BASE = 'https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD'

def load_meld():
    raw = Path('/content/meld_csv'); raw.mkdir(exist_ok=True)
    dfs = {}
    for name in ['train_sent_emo', 'dev_sent_emo', 'test_sent_emo']:
        p = raw / f'{name}.csv'
        if not p.exists():
            urllib.request.urlretrieve(f'{MELD_BASE}/{name}.csv', p)
        dfs[name.split('_')[0]] = pd.read_csv(p, encoding='utf-8')

    def norm(d):
        d = d.copy()
        d['utterance_id'] = ('dia' + d['Dialogue_ID'].astype(str) +
                             '_utt' + d['Utterance_ID'].astype(str))
        d['text'] = (d['Utterance'].astype(str)
                     .str.replace(r'\s+', ' ', regex=True).str.strip())
        d['true_label'] = d['Emotion'].astype(str).str.lower()
        return d[['utterance_id', 'text', 'true_label']]

    tr, va, te = norm(dfs['train']), norm(dfs['dev']), norm(dfs['test'])
    print(f'MELD: train={len(tr)} val={len(va)} test={len(te)} '
          f'| classes={sorted(te.true_label.unique())}', flush=True)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)

# ---------------- 3. model + training ----------------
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

class EncoderMLP(nn.Module):
    def __init__(self, model_name, ncls):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name,
                                                 attn_implementation='sdpa')
        h = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(h, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(256, ncls))
    def forward(self, ids, mask):
        out = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(pooled)

def make_loaders(tr, va, tok, l2i):
    pad_id = tok.pad_token_id
    def dl(df, shuf):
        ds = EmodDataset(df.text.tolist(), tok)
        ys = df.true_label.map(l2i).tolist()
        class DS2(Dataset):
            def __len__(self): return len(ds)
            def __getitem__(self, i):
                b = ds[i]; b['label'] = ys[i]; return b
        def cf(batch):
            ids, msk = collate(batch, pad_id)
            return ids, msk, torch.tensor([b['label'] for b in batch], dtype=torch.long)
        return DataLoader(DS2(), batch_size=BATCH, shuffle=shuf,
                          num_workers=2, collate_fn=cf, drop_last=False)
    return dl(tr, True), dl(va, False)

def predict(model, tok, df, classes, l2i, bs=64):
    model.eval()
    pad_id = tok.pad_token_id
    ds = EmodDataset(df.text.tolist(), tok)
    ys = df.true_label.map(l2i).values
    probs_all = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16,
                                         enabled=(DEVICE == 'cuda')):
        for i in range(0, len(ds), bs):
            batch = [ds[j] for j in range(i, min(i + bs, len(ds)))]
            ids, msk = collate(batch, pad_id)
            logits = model(ids.to(DEVICE), msk.to(DEVICE))
            probs_all.append(torch.softmax(logits.float(), -1).cpu().numpy())
    P = np.concatenate(probs_all)
    pred_idx = P.argmax(1)
    order = np.argsort(-P, axis=1)
    top1 = P[np.arange(len(P)), order[:, 0]]
    top2 = P[np.arange(len(P)), order[:, 1]] if P.shape[1] > 1 else np.zeros(len(P))
    t1c = [classes[i] for i in order[:, 0]]
    t2c = [classes[i] for i in order[:, 1]] if P.shape[1] > 1 else [''] * len(P)
    out = pd.DataFrame({
        'utterance_id': df.utterance_id.values, 'text': df.text.values,
        'true_label': df.true_label.values,
        'pred_label': [classes[i] for i in pred_idx],
        'is_correct': (pred_idx == ys),
        'top1_class': t1c, 'top1_score': top1,
        'top2_class': t2c, 'top2_score': top2,
        'margin': top1 - top2,
    })
    for j, c in enumerate(classes):
        out[f'prob_{c}'] = P[:, j]
    return out

def metrics_block(y_true, y_pred, classes, tag):
    acc = accuracy_score(y_true, y_pred)
    wf1 = f1_score(y_true, y_pred, average='weighted')
    mf1 = f1_score(y_true, y_pred, average='macro')
    print(f'  [{tag}] acc={acc:.4f} wf1={wf1:.4f} macroF1={mf1:.4f}', flush=True)
    return dict(acc=acc, wf1=wf1, macroF1=mf1)

def save_cm(y_true, y_pred, classes, outdir, name):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(
        outdir / f'cm_{name}.csv')
    try:
        plt.figure(figsize=(7, 5.5))
        plt.imshow(cm, cmap='Blues')
        plt.xticks(range(len(classes)), classes, rotation=45, ha='right')
        plt.yticks(range(len(classes)), classes)
        plt.xlabel('predicted'); plt.ylabel('true')
        plt.title(f'{name} confusion matrix')
        for i in range(len(classes)):
            for j in range(len(classes)):
                plt.text(j, i, cm[i, j], ha='center', va='center', fontsize=8)
        plt.tight_layout(); plt.savefig(outdir / f'cm_{name}.png', dpi=150)
        plt.close()
    except Exception as e:
        print('cm png skipped:', e)
    return cm

def train_one_model(train_df, val_df, test_df, classes, outdir, tag):
    l2i = {c: i for i, c in enumerate(classes)}
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = EncoderMLP(MODEL_NAME, len(classes)).to(DEVICE)

    enc_params = list(model.encoder.parameters())
    head_params = list(model.head.parameters())
    opt = torch.optim.AdamW([
        {'params': enc_params, 'lr': LR_ENC},
        {'params': head_params, 'lr': LR_HEAD},
    ], weight_decay=WD)

    tr_loader, _ = make_loaders(train_df, val_df, tok, l2i)
    opt_steps_per_epoch = (len(tr_loader) + ACCUM - 1) // ACCUM
    total_steps = EPOCHS * opt_steps_per_epoch
    sched = get_linear_schedule_with_warmup(
        opt, int(WARMUP_FRAC * total_steps), total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE == 'cuda'))
    ce = nn.CrossEntropyLoss()

    yva = val_df.true_label.map(l2i).values

    best_wf1, best_state, bad = -1.0, None, 0
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train(); tot_loss, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (ids, msk, yb) in enumerate(tr_loader):
            ids, msk, yb = ids.to(DEVICE), msk.to(DEVICE), yb.to(DEVICE)
            with torch.autocast('cuda', dtype=torch.float16,
                                enabled=(DEVICE == 'cuda')):
                logits = model(ids, msk)
                loss = ce(logits, yb) / ACCUM
            scaler.scale(loss).backward()
            if (step + 1) % ACCUM == 0 or (step + 1) == len(tr_loader):
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            tot_loss += loss.item() * ACCUM; nb += 1
        # validation
        pv = predict(model, tok, val_df, classes, l2i)
        vp = pv.pred_label.map(l2i).values
        vw = f1_score(yva, vp, average='weighted')
        va_acc = accuracy_score(yva, vp)
        print(f'  [{tag}] epoch {ep}/{EPOCHS} loss={tot_loss/max(nb,1):.4f} '
              f'val_wF1={vw:.4f} val_acc={va_acc:.4f} '
              f'({(time.time()-t0)/60:.1f}min)', flush=True)
        if vw > best_wf1:
            best_wf1, bad = vw, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            torch.save({'state_dict': best_state, 'classes': classes,
                        'model_name': MODEL_NAME, 'val_wf1': vw},
                       outdir / 'best_roberta.pt')
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f'  [{tag}] early stop at epoch {ep}', flush=True)
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    test_preds = predict(model, tok, test_df, classes, l2i)
    m = metrics_block(test_df.true_label.values, test_preds.pred_label.values,
                      classes, tag)
    save_cm(test_df.true_label.values, test_preds.pred_label.values,
            classes, outdir, 'roberta')

    # val preds with best checkpoint (for Phase-2 probes)
    val_preds = predict(model, tok, val_df, classes, l2i)
    test_preds.to_csv(outdir / 'preds_roberta.csv', index=False)
    val_preds.to_csv(outdir / 'preds_roberta_val.csv', index=False)
    test_df[['utterance_id', 'text', 'true_label']].to_pickle(
        outdir / 'test_utterances.pkl')
    val_df[['utterance_id', 'text', 'true_label']].to_pickle(
        outdir / 'val_utterances.pkl')

    with open(outdir / 'metrics_roberta.txt', 'w') as f:
        f.write(classification_report(test_df.true_label.values,
                                      test_preds.pred_label.values,
                                      labels=classes, digits=4))
        f.write(f'\nacc={m["acc"]:.4f} wf1={m["wf1"]:.4f} macroF1={m["macroF1"]:.4f}\n')
        f.write(f'best_val_wf1={best_wf1:.4f}\n')

    # single-model cross_model_analysis.csv (phase2-compatible schema)
    ca = pd.DataFrame({
        'utterance_id': test_preds.utterance_id,
        'text': test_preds.text,
        'true_label': test_preds.true_label,
        'correct_count': test_preds.is_correct.astype(int),
        'agreement_bucket': np.where(test_preds.is_correct,
                                     'roberta_correct', 'roberta_incorrect'),
        'is_correct_roberta': test_preds.is_correct,
        'pred_roberta': test_preds.pred_label,
        'top1_score_roberta': test_preds.top1_score,
        'top2_class_roberta': test_preds.top2_class,
        'top2_score_roberta': test_preds.top2_score,
        'margin_roberta': test_preds.margin,
    })
    ca.to_csv(outdir / 'cross_model_analysis.csv', index=False)

    del model, opt, sched, tr_loader
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return test_preds, val_preds, m, best_wf1

# ---------------- 4. run ----------------
print('=' * 70, flush=True)
print('PHASE 1 (roberta-base only) — text-only benchmark', flush=True)
print('=' * 70, flush=True)

summary_rows = []
for tag, loader, classes in [('iemocap', load_iemocap, IEM_CLASSES),
                             ('meld', load_meld, MELD_CLASSES)]:
    print(f'\n========== {tag.upper()} :: roberta ({MODEL_NAME}) ==========', flush=True)
    tr, va, te = loader()
    outdir = OUT / tag
    tp, vp, m, bw = train_one_model(tr, va, te, classes, outdir, tag)
    summary_rows.append({'dataset': tag, 'model': 'roberta',
                         'acc': round(m['acc'], 4), 'wF1': round(m['wf1'], 4),
                         'macroF1': round(m['macroF1'], 4),
                         'best_val_wf1': round(bw, 4)})
    del tr, va, te, tp, vp
    gc.collect()

summary = pd.DataFrame(summary_rows)
print('\n' + summary.to_string(index=False), flush=True)
summary.to_csv(OUT / 'final_summary.csv', index=False)
print('\nAll outputs in', OUT, flush=True)
print('DONE.', flush=True)
