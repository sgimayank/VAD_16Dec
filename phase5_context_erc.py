#!/usr/bin/env python3
"""
phase5_context_erc.py — Phase 5: Speaker-Aware Context + Target-Span Pooling
                        + Emotion-Anchored Contrastive Loss + Dialogue CRF

Strict ablation ladder on IEMOCAP (6-class) and MELD (7-class), roberta-base:
  Run A : past_only   context (k=5) + target-span pooling + CE
  Run B : past_future context (4 past + 2 future) + target-span pooling + CE
  Run C : best_context + EACL_lite (SupCon-to-anchors + anchor repulsion)
  Run D : frozen features of best A/B/C -> 2-layer BiGRU + linear-chain CRF
          over full ordered dialogues (emotion inertia / transitions)
  Opt.  : microsoft/deberta-v3-base Run-B replica + prob ensemble (P5_DEBERTA=1)

Context is assembled at TOKEN level (never truncates the target turn);
target_mask marks exactly the "[TARGET] speaker: utterance" segment for
mean-pooling. h_utt = concat(h_CLS, mean_pool(target_mask)) -> MLP head.

Outputs: <OUT>/win_victory/phase5/<dataset>/  (default OUT=/content/outputs)
Mirror : every artifact copied to <P5_MIRROR> (default Drive p5_artifacts)
         the moment it is written; restored on startup (crash-safe).

Colab :  python /content/VAD_16Dec/phase5_context_erc.py
Knobs  :  P5_DATASETS=iemocap,meld  P5_RUNS=A,B,C,D  P5_DEBERTA=1
          P5_OUT=...  P5_MIRROR=...
"""
import os, re, gc, json, random, tarfile, urllib.request, warnings, time
import shutil, pickle, subprocess, sys
from datetime import datetime
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
import matplotlib
matplotlib.use('Agg')

hf_logging.set_verbosity_error()
warnings.filterwarnings('ignore')

# ---------------- config ----------------
SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE, '|', torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', flush=True)

OUT = Path(os.environ.get('P5_OUT', '/content/outputs'))
WIN = OUT / 'win_victory'
P5 = WIN / 'phase5'
for ds in ['iemocap', 'meld']:
    (P5 / ds).mkdir(parents=True, exist_ok=True)

MIRROR = Path(os.environ.get('P5_MIRROR', '/content/drive/MyDrive/p5_artifacts'))
MIRROR_ON = MIRROR.parent.exists()

def log(msg, **_):
    print(f'[{datetime.now().strftime("%H:%M:%S")}] {msg}', flush=True)

def persist(path):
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
                shutil.copy2(src, dst); n += 1
            except Exception as e:
                log(f'  [restore] FAILED {src.name}: {e}')
    if n:
        log(f'[restore] recovered {n} artifact(s) from {MIRROR} -> {OUT}')

restore_from_mirror()
log(f'mirror={"ON -> " + str(MIRROR) if MIRROR_ON else "OFF"}')

P5_DATASETS = [d.strip() for d in os.environ.get('P5_DATASETS', 'iemocap,meld').split(',') if d.strip()]
P5_RUNS = set(os.environ.get('P5_RUNS', 'A,B,C,D').split(','))
P5_DEBERTA = os.environ.get('P5_DEBERTA', '0') == '1'

MAX_LEN = 384
FT_BS, FT_ACCUM = 8, 4
FT_EPOCHS, FT_PATIENCE = 6, 2
LR_ENC, LR_HEAD, WD, WARMUP_FRAC = 2e-5, 1e-4, 0.01, 0.10
EVAL_BS = 32
PAST_K, FUTURE_K = 5, 4   # past_only k=5 ; past_future 4 past + 2 future
SUPCON_W, REPEL_W, TAU = 0.2, 0.1, 0.1
CRF_EPOCHS, CRF_PATIENCE, CRF_BS, CRF_LR = 30, 5, 8, 1e-3

IEM_CLASSES = ['happy', 'sad', 'neutral', 'angry', 'excited', 'frustrated']
MELD_CLASSES = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
IEM_LABEL_MAP = {
    'neutral': 'neutral', 'anger': 'angry', 'frustration': 'frustrated',
    'sadness': 'sad', 'happiness': 'happy', 'excited': 'excited',
}
FOCUS_PAIRS = {
    'iemocap': [('happy', 'excited'), ('excited', 'happy'),
                ('frustrated', 'angry'), ('angry', 'frustrated')],
    'meld':    [('joy', 'neutral'), ('neutral', 'joy'),
                ('sadness', 'neutral'), ('neutral', 'sadness'),
                ('anger', 'neutral'), ('neutral', 'anger')],
}
MELD_RARE = ['fear', 'disgust']
DATASETS = {'iemocap': IEM_CLASSES, 'meld': MELD_CLASSES}
DESC = {
    'happy': 'The speaker feels happy, pleased, and content.',
    'sad': 'The speaker feels sad, down, and unhappy.',
    'neutral': 'The speaker feels neutral, calm, and unemotional.',
    'angry': 'The speaker feels angry, annoyed, and hostile.',
    'excited': 'The speaker feels excited, enthusiastic, and energetic.',
    'frustrated': 'The speaker feels frustrated, irritated, and impatient.',
    'anger': 'The speaker feels angry and irritated.',
    'disgust': 'The speaker feels disgusted and repulsed.',
    'fear': 'The speaker feels afraid, scared, and anxious.',
    'joy': 'The speaker feels joyful, happy, and delighted.',
    'sadness': 'The speaker feels sad and sorrowful.',
    'surprise': 'The speaker feels surprised and astonished.',
}
PHASE1_WF1 = {'iemocap': 0.5515, 'meld': 0.6297}
PHASE1_ACC = {'iemocap': 0.5549, 'meld': 0.6391}

# ---------------- data loading ----------------
IEM_TAR_CANDIDATES = ['/content/iemocap_text_audio.tar.gz', '/content/iemocap_audio.tar.gz']
IEM_DRIVE_IDS = ['1SEmJYIyRaowZ03x8X4uHcdBPYsAcjxhJ',
                 '1Qa9sM7RTJxveBUmCygjb4TnAM39_xwV5',
                 '1s1S6phAeJfNdAwglV8TSSCIafdwIAY6m']
EMOTIONS_JSON_URL = ('https://raw.githubusercontent.com/tae898/multimodal-datasets'
                     '/main/IEMOCAP/emotions.json')
UTT_RE = re.compile(r'^(Ses\d+[MF])_(.+)_([MF])(\d+)$')   # (prefix, body, spk, turn)
LINE_RE = re.compile(r'^(\S+) \[[\d.]+-[\d.]+\]: (.*)$')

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
    raise SystemExit('IEMOCAP tar not found')

def extract_transcripts(tar_path):
    cache = Path('/content/iemocap_transcripts.json')
    if cache.exists():
        return json.load(open(cache))
    raw = Path('/content/iemocap_transcripts_txt')
    raw.mkdir(exist_ok=True)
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
            m = LINE_RE.match(line.strip())
            if m and m.group(1) not in trans:
                trans[m.group(1)] = m.group(2).strip()
    json.dump(trans, open(cache, 'w'))
    return trans

def iemocap_structure(df):
    """uid -> (dlg_id, sort_key, speaker_tag). Uses transcript FILE order when
    files are per-dialogue (validated); else falls back to utt-id parsing."""
    uids = set(df.utterance_id)
    cache = Path('/content/iemocap_dialog_order_v2.json')
    if cache.exists():
        omap = json.load(open(cache))
    else:
        omap = {}
        raw = Path('/content/iemocap_transcripts_txt')
        files = [p for p in sorted(raw.rglob('*.txt'))
                 if 'transcription' in str(p).lower()]
        # validate: do files each contain a single dialogue (per utt-id regex)?
        single = 0; total = 0
        parsed = {}   # path -> list of (uid, dlg, spk_letter)
        for path in files:
            dlgs = set(); rows = []
            for line in open(path, errors='ignore'):
                m = LINE_RE.match(line.strip())
                if not m:
                    continue
                mm = UTT_RE.match(m.group(1))
                if mm:
                    dlgs.add(mm.group(1) + '_' + mm.group(2))
                    rows.append((m.group(1), mm.group(1) + '_' + mm.group(2),
                                 mm.group(3)))
            total += 1
            if len(dlgs) <= 1 and rows:
                single += 1
            parsed[path] = rows
        frac = single / max(total, 1)
        print(f'IEMOCAP transcript files: {total} files, {frac:.0%} single-dialogue '
              f'-> {"file-order" if frac > 0.8 else "id-fallback"}', flush=True)
        for fi, (path, rows) in enumerate(parsed.items()):
            for n, (uid, dlg, spk) in enumerate(rows):
                if uid not in omap:
                    omap[uid] = [dlg, fi * 100000 + n, spk]
        omap['_fileorder_frac'] = frac
        json.dump(omap, open(cache, 'w'))
    frac = omap.pop('_fileorder_frac', 1.0)
    struct = {}
    nfiles = max((int(v[1]) // 100000 for k, v in omap.items()
                  if not k.startswith('_')), default=0) + 1
    for uid in uids:
        mm = UTT_RE.match(uid)
        if mm:
            dlg = mm.group(1) + '_' + mm.group(2)
            spk_letter, num = mm.group(3), int(mm.group(4))
        else:
            dlg, spk_letter, num = uid, '?', 0
        if uid in omap and frac > 0.8:
            dlg2, skey, _ = omap[uid]
            struct[uid] = (dlg2, float(skey), spk_letter)
        else:
            # uncovered uids sort after all file-ordered turns within a dialogue
            struct[uid] = (dlg, float(nfiles * 100000 + num), spk_letter)
    return struct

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
    assert cov > 0.95, f'IEMOCAP transcript coverage {cov:.1%} < 95%'
    struct = iemocap_structure(df)
    df['dlg_id'] = df.utterance_id.map(lambda u: struct[u][0])
    df['sort_key'] = df.utterance_id.map(lambda u: struct[u][1])
    df['speaker_tag'] = df.utterance_id.map(
        lambda u: {'F': 'SpeakerA', 'M': 'SpeakerB'}.get(struct[u][2], 'Speaker'))
    pool = df[df.split_key == 'trainval'].drop(columns='split_key')
    te = df[df.split_key == 'test'].drop(columns='split_key')
    tr, va = train_test_split(pool, test_size=0.10, stratify=pool.true_label,
                              random_state=SEED)
    tr, va, te = [finish_structure(d) for d in (tr, va, te)]
    print(f'IEMOCAP: train={len(tr)} val={len(va)} test={len(te)} '
          f'dialogues={df.dlg_id.nunique()}', flush=True)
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
        assert len(dfs[name.split('_')[0]]) > 500, f'{name}.csv too small'
    def norm(d):
        d = d.copy()
        d['utterance_id'] = ('dia' + d['Dialogue_ID'].astype(str) +
                             '_utt' + d['Utterance_ID'].astype(str))
        d['text'] = d['Utterance'].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
        d['true_label'] = d['Emotion'].astype(str).str.lower()
        d['dlg_id'] = 'dia' + d['Dialogue_ID'].astype(str)
        d['sort_key'] = d['Utterance_ID'].astype(float)
        d['speaker_tag'] = d['Speaker'].astype(str)
        return d[['utterance_id', 'text', 'true_label', 'dlg_id',
                  'sort_key', 'speaker_tag']]
    tr, va, te = norm(dfs['train']), norm(dfs['dev']), norm(dfs['test'])
    tr, va, te = [finish_structure(d) for d in (tr, va, te)]
    print(f'MELD: train={len(tr)} val={len(va)} test={len(te)} '
          f'dialogues={tr.dlg_id.nunique() + va.dlg_id.nunique() + te.dlg_id.nunique()}',
          flush=True)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)

def finish_structure(df):
    """Sort by dialogue+turn, add turn_idx and speaker_changed flag."""
    df = df.sort_values(['dlg_id', 'sort_key']).reset_index(drop=True)
    df['turn_idx'] = df.groupby('dlg_id').cumcount()
    prev = df.groupby('dlg_id')['speaker_tag'].shift()
    df['spk_changed'] = (df['speaker_tag'] != prev).astype(int)
    df.loc[df['turn_idx'] == 0, 'spk_changed'] = 0
    return df

LOADERS = {'iemocap': load_iemocap, 'meld': load_meld}

# ---------------- context sample assembly ----------------
def build_samples_for_split(df_target, ctx_df, mode, tok):
    """Tokenized context samples for df_target rows. Context turns are drawn
    from ctx_df — the FULL dialogue pool (for IEMOCAP tr/va this is all of
    S1-4 so context is never fragmented by the utterance-level tr/va split;
    text/speaker only, no labels -> no leakage)."""
    turn_ids = {}
    for r in ctx_df.itertuples():
        if r.utterance_id not in turn_ids:
            turn_ids[r.utterance_id] = tok(
                f'{r.speaker_tag}: {r.text}',
                add_special_tokens=False)['input_ids']
    dlg_turns = {}
    for dlg, grp in ctx_df.groupby('dlg_id', sort=False):
        grp = grp.sort_values('sort_key')
        dlg_turns[dlg] = [(r.utterance_id, turn_ids[r.utterance_id])
                          for r in grp.itertuples()]
    dlg_pos = {d: {u: i for i, (u, _) in enumerate(ts)}
               for d, ts in dlg_turns.items()}
    ids_out, tm_out = [], []
    for r in df_target.itertuples():
        ts = dlg_turns.get(r.dlg_id)
        i = dlg_pos.get(r.dlg_id, {}).get(r.utterance_id)
        if ts is None or i is None:
            tgt = turn_ids.get(r.utterance_id)
            if tgt is None:
                tgt = tok(f'{r.speaker_tag}: {r.text}',
                          add_special_tokens=False)['input_ids']
            ids, tm = assemble_sample([], tgt, [], mode, tok)
        else:
            past = [t[1] for t in ts[:i]]
            fut = [t[1] for t in ts[i + 1:]]
            ids, tm = assemble_sample(past, ts[i][1], fut, mode, tok)
        ids_out.append(ids); tm_out.append(tm)
    return ids_out, tm_out

def assemble_sample(past_ids, target_ids, future_ids, mode, tok):
    bos, sep, eos = tok.bos_token_id, tok.sep_token_id, tok.eos_token_id
    BUD = MAX_LEN - 2
    tids = target_ids[:BUD]
    seq = [bos]; tmask = [0]
    def add(ids, is_t):
        seq.extend(ids); tmask.extend([1 if is_t else 0] * len(ids))
    if mode == 'past_only':
        chosen, used = [], len(tids)
        for t in reversed(past_ids[-PAST_K:]):
            c = len(t) + 1
            if used + c <= BUD:
                chosen.insert(0, t); used += c
        for t in chosen:
            add(t, False); add([sep], False)
        add(tids, True)
    else:  # past_future
        pa = tok('[PAST]', add_special_tokens=False)['input_ids']
        ta = tok('[TARGET]', add_special_tokens=False)['input_ids']
        fa = tok('[FUTURE]', add_special_tokens=False)['input_ids']
        tgt_seg = ta + tids
        used = len(tgt_seg) + 1                     # target seg + its sep
        chosen_p = []
        for t in reversed(past_ids[-FUTURE_K:]):    # up to 4 past
            c = len(t) + 1
            if used + c <= BUD:
                chosen_p.insert(0, t); used += c
        chosen_f = []
        for t in future_ids[:2]:                    # up to 2 future
            c = len(t) + 1
            if used + c <= BUD:
                chosen_f.append(t); used += c
        first = True
        for t in chosen_p:
            add((pa + t) if first else t, False); first = False
            add([sep], False)
        add(tgt_seg, True); add([sep], False)
        first = True
        for t in chosen_f:
            add((fa + t) if first else t, False); first = False
            add([sep], False)
    add([eos], False)
    return seq, tmask

def get_samples(tag, mode, tok, splits, ctx_map, suffix='roberta'):
    """Cached tokenized context samples per split (keyed by tokenizer too —
    DeBERTa needs its own ids/tmask)."""
    ck = WIN / 'p5_cache' / f'{tag}_{mode}_{suffix}_v2.pkl'
    if ck.exists():
        return pickle.load(open(ck, 'rb'))
    out = {}
    for name in ['train', 'val', 'test']:
        ids, tm = build_samples_for_split(splits[name], ctx_map[name], mode, tok)
        out[name] = (ids, tm)
        log(f'  [{tag}/{mode}] tokenized {name}: {len(ids)} seqs')
    ck.parent.mkdir(exist_ok=True)
    pickle.dump(out, open(ck, 'wb'))
    persist(ck)
    return out

class CtxDataset(Dataset):
    def __init__(self, ids_list, tm_list, y=None):
        self.ids, self.tm, self.y = ids_list, tm_list, y
        self.n = len(ids_list)
    def __len__(self): return self.n
    def __getitem__(self, i):
        b = dict(ids=self.ids[i], tmask=self.tm[i])
        if self.y is not None:
            b['label'] = int(self.y[i])
        return b

def collate_ctx(batch, pad_id):
    L = max(len(b['ids']) for b in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    msk = torch.zeros((B, L), dtype=torch.long)
    tm = torch.zeros((B, L), dtype=torch.long)
    for i, b in enumerate(batch):
        l = len(b['ids'])
        ids[i, :l] = torch.tensor(b['ids'])
        msk[i, :l] = 1
        tm[i, :l] = torch.tensor(b['tmask'])
    out = (ids, msk, tm)
    if 'label' in batch[0]:
        out += (torch.tensor([b['label'] for b in batch], dtype=torch.long),)
    return out

# ---------------- model ----------------
class CtxModel(nn.Module):
    def __init__(self, model_name, ncls):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(
                model_name, attn_implementation='sdpa')
        except Exception:
            self.encoder = AutoModel.from_pretrained(model_name)
        D = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(2 * D, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(0.3))
        self.cls_head = nn.Linear(256, ncls)
        self.proj = nn.Linear(256, 256)
        self.anchors = nn.Parameter(torch.randn(ncls, 256) * 0.02)
    def forward(self, ids, mask, tmask):
        out = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        cls = out[:, 0]
        m = tmask.unsqueeze(-1).float()
        tgt = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        emb = self.head(torch.cat([cls, tgt], dim=1))
        return self.cls_head(emb), emb

def init_anchors(model, classes, tok):
    """Initialize emotion anchors by encoding class descriptions with the
    (still-pretrained) encoder, random-projected to 256-d, L2-normalized."""
    descs = [DESC.get(c, f'The speaker feels {c}.') for c in classes]
    enc = tok(descs, padding=True, truncation=True, max_length=64,
              return_tensors='pt').to(DEVICE)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16,
                                         enabled=(DEVICE == 'cuda')):
        hs = model.encoder(**enc).last_hidden_state.float()
    m = enc['attention_mask'].unsqueeze(-1).float()
    h = (hs * m).sum(1) / m.sum(1).clamp(min=1.0)          # [C,768]
    g = torch.Generator(device='cpu').manual_seed(SEED)
    R = (torch.randn(h.size(1), 256, generator=g) / (h.size(1) ** 0.5)
         ).to(DEVICE)
    A = F.normalize(h @ R, dim=1)
    model.anchors.data = A.detach()
    del enc, hs, h, R
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()

def supcon_loss(z, y, anchors, tau=TAU):
    """Supervised contrastive: positives = same-class batch samples + own
    class anchor; anchors of all classes also act as negatives."""
    B = z.size(0); C = anchors.size(0)
    A = F.normalize(anchors, dim=1)
    feats = torch.cat([z, A], 0)                            # [B+C,256]
    lab = torch.cat([y, torch.arange(C, device=y.device)])
    sim = torch.matmul(z, feats.t()) / tau                  # [B,B+C]
    self_mask = torch.zeros(B, B + C, dtype=torch.bool, device=z.device)
    self_mask[torch.arange(B), torch.arange(B)] = True
    sim = sim.masked_fill(self_mask, float('-inf'))
    pos_mask = (lab[None, :] == y[:, None]) & ~self_mask
    denom = torch.logsumexp(sim, dim=1)
    numer = torch.logsumexp(sim.masked_fill(~pos_mask, float('-inf')), dim=1)
    return (denom - numer).mean()

def anchor_repel_loss(anchors):
    A = F.normalize(anchors, dim=1)
    sim = A @ A.t()
    n = sim.size(0)
    keep = torch.triu(torch.ones(n, n, dtype=torch.bool, device=sim.device),
                      diagonal=1)
    vals = sim[keep]
    if vals.numel() == 0:
        return torch.tensor(0.0, device=anchors.device)
    return vals.topk(min(2, vals.numel())).values.mean()

# ---------------- training ----------------
def run_finetune(tag, mode, use_eacl, run_name, classes, tr, va, te,
                 samples_tr, samples_va, samples_te, model_name='roberta-base',
                 lr_enc=LR_ENC, fp16=True, grad_ckpt=False):
    l2i = {c: i for i, c in enumerate(classes)}
    ncls = len(classes)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if DEVICE == 'cuda':
        torch.cuda.manual_seed_all(SEED)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = CtxModel(model_name, ncls).to(DEVICE)
    if use_eacl:
        init_anchors(model, classes, tok)
        print(f'  [{tag}/{run_name}] anchors initialized from descriptions',
              flush=True)
    if grad_ckpt and DEVICE == 'cuda':
        try:
            model.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})
            model.encoder.enable_input_require_grads()
        except Exception:
            try:
                model.encoder.gradient_checkpointing_enable()
                model.encoder.enable_input_require_grads()
            except Exception as e:
                print(f'  [{tag}/{run_name}] grad-checkpoint unavailable: {e}',
                      flush=True)

    pad_id = tok.pad_token_id
    ytr = tr.true_label.map(l2i).values
    ds_tr = CtxDataset(samples_tr[0], samples_tr[1], ytr)
    def cf_train(batch):
        ids, msk, tm, yb = collate_ctx(batch, pad_id)
        return ids, msk, tm, yb
    loader = DataLoader(ds_tr, batch_size=FT_BS, shuffle=True,
                        num_workers=2, collate_fn=cf_train, drop_last=False)

    enc_params = list(model.encoder.parameters())
    head_params = (list(model.head.parameters()) + list(model.cls_head.parameters())
                   + list(model.proj.parameters()) + [model.anchors])
    opt = torch.optim.AdamW([
        {'params': enc_params, 'lr': lr_enc},
        {'params': head_params, 'lr': LR_HEAD},
    ], weight_decay=WD)
    opt_steps = (len(loader) + FT_ACCUM - 1) // FT_ACCUM
    total_steps = FT_EPOCHS * opt_steps
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP_FRAC * total_steps),
                                            total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(fp16 and DEVICE == 'cuda'))
    ce = nn.CrossEntropyLoss()
    amp_dtype = torch.float16 if fp16 else torch.bfloat16

    yva = va.true_label.map(l2i).values
    best_wf1, best_state, bad = -1.0, None, 0
    t0 = time.time()
    if DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, FT_EPOCHS + 1):
        model.train(); tot, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (ids, msk, tm, yb) in enumerate(loader):
            ids, msk, tm, yb = ids.to(DEVICE), msk.to(DEVICE), tm.to(DEVICE), yb.to(DEVICE)
            with torch.autocast('cuda', dtype=amp_dtype,
                                enabled=(DEVICE == 'cuda' and fp16)):
                logits, emb = model(ids, msk, tm)
                loss = ce(logits, yb)
                if use_eacl:
                    z = F.normalize(model.proj(emb), dim=1)
                    loss = (loss + SUPCON_W * supcon_loss(z, yb, model.anchors)
                            + REPEL_W * anchor_repel_loss(model.anchors))
                loss = loss / FT_ACCUM
            scaler.scale(loss).backward()
            if (step + 1) % FT_ACCUM == 0 or (step + 1) == len(loader):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            tot += loss.item() * FT_ACCUM; nb += 1
        pv = predict_probs(model, samples_va, va, classes, l2i, EVAL_BS, tok)
        vw = f1_score(yva, pv.pred_label.map(l2i).values, average='weighted')
        print(f'  [{tag}/{run_name}] ep{ep}/{FT_EPOCHS} loss={tot/max(nb,1):.4f} '
              f'val_wF1={vw:.4f} ({(time.time()-t0)/60:.1f}min)', flush=True)
        if vw > best_wf1:
            best_wf1, bad = vw, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= FT_PATIENCE:
                print(f'  [{tag}/{run_name}] early stop ep{ep}', flush=True)
                break
    train_sec = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if DEVICE == 'cuda' else 0.0
    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    pv_val = predict_probs(model, samples_va, va, classes, l2i, EVAL_BS, tok)
    pv_te = predict_probs(model, samples_te, te, classes, l2i, EVAL_BS, tok)
    ckpt = P5 / tag / f'ckpt_{run_name}.pt'
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt)
    persist(ckpt)
    yte = te.true_label.values; ypr = pv_te.pred_label.values
    met = dict(acc=accuracy_score(yte, ypr),
               wf1=f1_score(yte, ypr, average='weighted'),
               macroF1=f1_score(yte, ypr, average='macro'),
               val_wf1=best_wf1, train_min=round(train_sec / 60, 1),
               peak_gb=round(peak_gb, 2))
    del model, opt, sched, loader, ds_tr
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return met, pv_val, pv_te

@torch.no_grad()
def predict_probs(model, samples, df, classes, l2i, bs, tok):
    model.eval()
    pad_id = tok.pad_token_id
    ids_l, tm_l = samples
    ys = df.true_label.map(l2i).values
    probs = []
    n = len(ids_l)
    for i in range(0, n, bs):
        batch = [{'ids': ids_l[j], 'tmask': tm_l[j]} for j in range(i, min(i + bs, n))]
        ids, msk, tm = collate_ctx(batch, pad_id)
        ids, msk, tm = ids.to(DEVICE), msk.to(DEVICE), tm.to(DEVICE)
        with torch.autocast('cuda', dtype=torch.float16, enabled=(DEVICE == 'cuda')):
            logits, emb = model(ids, msk, tm)
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    P = np.concatenate(probs)
    order = np.argsort(-P, axis=1)
    out = pd.DataFrame({'utterance_id': df.utterance_id.values,
                        'text': df.text.values,
                        'true_label': df.true_label.values,
                        'dlg_id': df.dlg_id.values,
                        'turn_idx': df.turn_idx.values,
                        'spk_changed': df.spk_changed.values,
                        'pred_label': [classes[i] for i in P.argmax(1)],
                        'is_correct': (P.argmax(1) == ys),
                        'margin': P[np.arange(len(P)), order[:, 0]] -
                                  P[np.arange(len(P)), order[:, 1]]})
    for ci, c in enumerate(classes):
        out[f'p_{c}'] = P[:, ci]
    return out

# ---------------- Run D: BiGRU + CRF ----------------
def get_crf_class():
    for mod in ('torchcrf', 'pytorch_crf'):
        try:
            m = __import__(mod, fromlist=['CRF'])
            return m.CRF
        except Exception:
            continue
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
                           'pytorch-crf'])
    for mod in ('torchcrf', 'pytorch_crf'):
        try:
            m = __import__(mod, fromlist=['CRF'])
            return m.CRF
        except Exception:
            continue
    raise ImportError('no CRF implementation found (tried torchcrf, pytorch_crf)')

@torch.no_grad()
def extract_run_features(model, samples, bs, tok):
    """emb256 + probs for every utterance (for CRF)."""
    model.eval()
    pad_id = tok.pad_token_id
    ids_l, tm_l = samples
    embs, probs = [], []
    for i in range(0, len(ids_l), bs):
        batch = [{'ids': ids_l[j], 'tmask': tm_l[j]}
                 for j in range(i, min(i + bs, len(ids_l)))]
        ids, msk, tm = collate_ctx(batch, pad_id)
        ids, msk, tm = ids.to(DEVICE), msk.to(DEVICE), tm.to(DEVICE)
        with torch.autocast('cuda', dtype=torch.float16,
                            enabled=(DEVICE == 'cuda')):
            logits, emb = model(ids, msk, tm)
        embs.append(emb.float().cpu().numpy())
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(embs), np.concatenate(probs)

def run_crf(tag, classes, tr, va, te, best_run, samples_map, tok, mdir):
    meta_p = mdir / 'crf_meta.json'
    if (mdir / 'preds_D_crf.csv').exists() and meta_p.exists():
        meta = json.load(open(meta_p))
        pdf = pd.read_csv(mdir / 'preds_D_crf.csv')
        log(f'[{tag}/CRF] artifacts found — skipping', flush=True)
        return meta['met'], meta['inertia'], pdf
    CRF = get_crf_class()
    l2i = {c: i for i, c in enumerate(classes)}
    ncls = len(classes)
    model_name = 'roberta-base'
    model = CtxModel(model_name, ncls).to(DEVICE)
    sd = torch.load(P5 / tag / f'ckpt_{best_run}.pt', map_location=DEVICE)
    model.load_state_dict(sd)
    del sd

    data = {}
    for split_name, df, samples in [('train', tr, samples_map['train']),
                                     ('val', va, samples_map['val']),
                                     ('test', te, samples_map['test'])]:
        emb, probs = extract_run_features(model, samples, EVAL_BS * 2, tok)
        groups = []
        for dlg, grp in df.groupby('dlg_id', sort=False):
            idx = grp.index.to_numpy()
            X = np.concatenate(
                [emb[idx], probs[idx],
                 df.spk_changed.values[idx].reshape(-1, 1).astype(np.float32)],
                axis=1).astype(np.float32)
            y = df.true_label.values[idx]
            groups.append((X, np.array([l2i[c] for c in y])))
        data[split_name] = groups
        log(f'  [{tag}/CRF] {split_name}: {len(groups)} dialogues, '
            f'{sum(len(g[0]) for g in groups)} utts', flush=True)
    del model
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()

    feat_dim = data['train'][0][0].shape[1]
    gru = nn.GRU(feat_dim, 128, num_layers=2, batch_first=True,
                 bidirectional=True, dropout=0.3).to(DEVICE)
    emit = nn.Linear(256, ncls).to(DEVICE)
    crf = CRF(ncls, batch_first=True).to(DEVICE)
    params = list(gru.parameters()) + list(emit.parameters()) + list(crf.parameters())
    opt = torch.optim.AdamW(params, lr=CRF_LR, weight_decay=1e-4)

    def batchify(groups, idxs):
        seqs = [groups[i] for i in idxs]
        T = max(len(s[0]) for s in seqs)
        B = len(seqs)
        X = np.zeros((B, T, feat_dim), dtype=np.float32)
        tags = np.zeros((B, T), dtype=np.int64)
        mask = np.zeros((B, T), dtype=np.uint8)
        for b, (xg, yg) in enumerate(seqs):
            L = len(xg)
            X[b, :L] = xg; tags[b, :L] = yg; mask[b, :L] = True
        return (torch.tensor(X, device=DEVICE),
                torch.tensor(tags, device=DEVICE),
                torch.tensor(mask, device=DEVICE))

    @torch.no_grad()
    def decode_split(groups):
        gru.eval(); emit.eval(); crf.eval()
        preds = []
        for i in range(0, len(groups), 16):
            X, tags, mask = batchify(groups, list(range(i, min(i + 16, len(groups)))))
            o, _ = gru(X)
            em = emit(o)
            dec = crf.decode(em, mask)
            for b, d in enumerate(dec):
                L = int(mask[b].sum())
                preds.extend(d[:L])
        return np.array(preds)

    tr_groups, va_groups, te_groups = (data['train'], data['val'], data['test'])
    yva = np.concatenate([g[1] for g in va_groups])
    yte = np.concatenate([g[1] for g in te_groups])
    best_v, best_state, bad = -1.0, None, 0
    t0 = time.time()
    for ep in range(1, CRF_EPOCHS + 1):
        gru.train(); emit.train(); crf.train()
        order = np.random.permutation(len(tr_groups))
        tot, nb = 0.0, 0
        for i in range(0, len(order), CRF_BS):
            X, tags, mask = batchify(tr_groups, order[i:i + CRF_BS].tolist())
            o, _ = gru(X)
            em = emit(o)
            nll = -crf(em, tags, mask=mask, reduction='none')
            loss = nll.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += loss.item(); nb += 1
        pv = decode_split(va_groups)
        vw = f1_score(yva, pv, average='weighted')
        print(f'  [{tag}/CRF] ep{ep}/{CRF_EPOCHS} nll={tot/max(nb,1):.3f} '
              f'val_wF1={vw:.4f} ({(time.time()-t0)/60:.1f}min)', flush=True)
        if vw > best_v:
            best_v, bad = vw, 0
            best_state = ({k: v.detach().cpu().clone() for k, v in gru.state_dict().items()},
                          {k: v.detach().cpu().clone() for k, v in emit.state_dict().items()},
                          {k: v.detach().cpu().clone() for k, v in crf.state_dict().items()})
        else:
            bad += 1
            if bad >= CRF_PATIENCE:
                break
    if best_state is not None:
        gru.load_state_dict(best_state[0]); emit.load_state_dict(best_state[1])
        crf.load_state_dict(best_state[2])
        gru.to(DEVICE); emit.to(DEVICE); crf.to(DEVICE)
    pt = decode_split(te_groups)
    met = dict(acc=accuracy_score(yte, pt),
               wf1=f1_score(yte, pt, average='weighted'),
               macroF1=f1_score(yte, pt, average='macro'), val_wf1=best_v)
    # transition matrix diagnostics
    T = crf.transitions.detach().cpu().numpy()          # [C,C]
    Tn = T - T.max(1, keepdims=True)
    Tn = np.exp(Tn); Tn /= Tn.sum(1, keepdims=True)
    diag = np.diag(Tn)
    inertia = float(diag.mean())
    print(f'  [{tag}/CRF] TEST acc={met["acc"]:.4f} wF1={met["wf1"]:.4f} '
          f'macroF1={met["macroF1"]:.4f} | CRF inertia (mean diag)={inertia:.3f}',
          flush=True)
    print('  CRF transition matrix (row-normalized):')
    print(pd.DataFrame(Tn.round(3), index=classes, columns=classes).to_string())
    pd.DataFrame(Tn, index=classes, columns=classes).to_csv(
        mdir / 'crf_transitions.csv')
    persist(mdir / 'crf_transitions.csv')
    # per-utterance preds for csv: re-decode test dialogues in group order
    gru.eval(); emit.eval(); crf.eval()
    rows = []
    te_sorted = te.reset_index(drop=True)
    for (Xg, _), (_, grp) in zip(te_groups,
                                 te_sorted.groupby('dlg_id', sort=False)):
        X = torch.tensor(Xg[None], device=DEVICE)
        mask = torch.ones(1, len(Xg), dtype=torch.uint8, device=DEVICE)
        o, _ = gru(X); em = emit(o)
        dec = crf.decode(em, mask)[0]
        L = len(Xg)
        for (_, r), p in zip(grp.iloc[:L].iterrows(), dec[:L]):
            rows.append(dict(utterance_id=r.utterance_id, text=r.text,
                             true_label=r.true_label, pred_label=classes[p],
                             dlg_id=r.dlg_id, turn_idx=r.turn_idx))
    pdf = pd.DataFrame(rows)
    pdf.to_csv(mdir / 'preds_D_crf.csv', index=False)
    persist(mdir / 'preds_D_crf.csv')
    json.dump({'met': {k: float(v) for k, v in met.items()},
               'inertia': float(inertia)}, open(mdir / 'crf_meta.json', 'w'))
    persist(mdir / 'crf_meta.json')
    del gru, emit, crf, data
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return met, inertia, pdf

# ---------------- report helpers ----------------
def pair_counts(pdf, classes_tag):
    out = {}
    for a, b in FOCUS_PAIRS[classes_tag]:
        out[f'{a}->{b}'] = int(((pdf.true_label == a) &
                                (pdf.pred_label == b)).sum())
    return out

def rare_recalls(pdf, classes_tag):
    out = {}
    for c in MELD_RARE if classes_tag == 'meld' else []:
        m = pdf.true_label == c
        out[f'recall_{c}'] = float((pdf.pred_label[m] == c).mean()) if m.sum() else np.nan
    return out

def execute_run(tag, run_name, mode, use_eacl, classes, tr, va, te,
                samples_getter, mdir, run_records, summary_rows,
                model_name='roberta-base', lr_enc=LR_ENC, fp16=True,
                grad_ckpt=False):
    """Train a run — or skip if checkpoint+preds already exist (crash-safe)."""
    ckpt = P5 / tag / f'ckpt_{run_name}.pt'
    csv_v = mdir / f'preds_{run_name}_val.csv'
    csv_t = mdir / f'preds_{run_name}_test.csv'
    if ckpt.exists() and csv_v.exists() and csv_t.exists():
        log(f'[{tag}/{run_name}] artifacts found — skipping training', flush=True)
        pv_v = pd.read_csv(csv_v); pv_t = pd.read_csv(csv_t)
        met = dict(
            acc=accuracy_score(pv_t.true_label, pv_t.pred_label),
            wf1=f1_score(pv_t.true_label, pv_t.pred_label, average='weighted'),
            macroF1=f1_score(pv_t.true_label, pv_t.pred_label, average='macro'),
            val_wf1=f1_score(pv_v.true_label, pv_v.pred_label,
                             average='weighted'),
            train_min=np.nan, peak_gb=np.nan)
    else:
        samples = samples_getter()
        met, pv_v, pv_t = run_finetune(
            tag, mode, use_eacl, run_name, classes, tr, va, te,
            samples['train'], samples['val'], samples['test'],
            model_name=model_name, lr_enc=lr_enc, fp16=fp16,
            grad_ckpt=grad_ckpt)
        pv_v.to_csv(csv_v, index=False); pv_t.to_csv(csv_t, index=False)
        persist(csv_v); persist(csv_t)
    run_records[run_name] = (met, mode, met['val_wf1'])
    summary_rows.append(dict(dataset=tag, run=run_name, **met,
                             **pair_counts(pv_t, tag),
                             **rare_recalls(pv_t, tag)))
    del pv_v, pv_t
    gc.collect()
    return met

# ---------------- run ----------------
print('=' * 72, flush=True)
print('PHASE 5 — Context ERC: target-span pooling + EACL + dialogue CRF', flush=True)
print(f'datasets={P5_DATASETS} runs={sorted(P5_RUNS)} deberta={P5_DEBERTA}', flush=True)
print('=' * 72, flush=True)

summary_rows = []
BASE_WF1 = {}
for tag in P5_DATASETS:
    classes = DATASETS[tag]
    mdir = P5 / tag
    mdir.mkdir(parents=True, exist_ok=True)
    tr, va, te = LOADERS[tag]()
    tok = AutoTokenizer.from_pretrained('roberta-base')

    # baseline preds if available (phase1) -> summary row + delta reference
    base_pdf = None
    base_wf1 = PHASE1_WF1[tag]
    bp = OUT / tag / 'preds_roberta.csv'
    if not bp.exists():
        bp = WIN / tag / 'preds_roberta.csv'   # post-consolidation location
    if bp.exists():
        base_pdf = pd.read_csv(bp)
        if {'true_label', 'pred_label'} <= set(base_pdf.columns):
            yb, pb = base_pdf.true_label.values, base_pdf.pred_label.values
            bmet = dict(acc=accuracy_score(yb, pb),
                        wf1=f1_score(yb, pb, average='weighted'),
                        macroF1=f1_score(yb, pb, average='macro'),
                        val_wf1=np.nan, train_min=0.0, peak_gb=0.0)
            base_wf1 = bmet['wf1']
            summary_rows.append(dict(dataset=tag, run='0_phase1_baseline', **bmet,
                                     **pair_counts(base_pdf, tag),
                                     **rare_recalls(base_pdf, tag)))
            log(f'[{tag}] phase1 baseline from preds: wF1={base_wf1:.4f}')
        else:
            log(f'[{tag}] {bp} lacks true/pred_label cols — using constants')
    BASE_WF1[tag] = base_wf1

    run_records = {}   # run_name -> (met, mode, val_wf1)
    sample_cache = {}
    splits = {'train': tr, 'val': va, 'test': te}
    # context pool: IEMOCAP tr/va share ALL S1-4 turns (unfragmented context,
    # matches test-time full-dialogue conditions); MELD splits are already
    # dialogue-disjoint so each split is its own context pool.
    if tag == 'iemocap':
        ctx_pool = pd.concat([tr, va], ignore_index=True)
        ctx_map = {'train': ctx_pool, 'val': ctx_pool, 'test': te}
    else:
        ctx_map = {'train': tr, 'val': va, 'test': te}
    modes_needed = set()
    if 'A' in P5_RUNS: modes_needed.add('past_only')
    if 'B' in P5_RUNS or 'C' in P5_RUNS or P5_DEBERTA: modes_needed.add('past_future')
    for mode in modes_needed:
        sample_cache[mode] = get_samples(tag, mode, tok, splits, ctx_map)

    # ---- Run A ----
    if 'A' in P5_RUNS:
        execute_run(tag, 'A_past_only', 'past_only', False, classes, tr, va, te,
                    lambda: sample_cache['past_only'], mdir, run_records,
                    summary_rows)

    # ---- Run B ----
    if 'B' in P5_RUNS:
        execute_run(tag, 'B_past_future', 'past_future', False, classes,
                    tr, va, te, lambda: sample_cache['past_future'], mdir,
                    run_records, summary_rows)

    # ---- optional DeBERTa Run-B replica (own tokenizer -> own samples) ----
    if P5_DEBERTA and 'B' in P5_RUNS:
        deb_done = ((P5 / tag / 'ckpt_B_deberta.pt').exists()
                    and (mdir / 'preds_B_deberta_test.csv').exists()
                    and (mdir / 'preds_B_deberta_val.csv').exists())
        if deb_done:
            deb_samples = None
        else:
            tok_deb = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base')
            deb_samples = {sn: build_samples_for_split(d, ctx_map[sn],
                                                       'past_future', tok_deb)
                           for sn, d in splits.items()}
        execute_run(tag, 'B_deberta', 'past_future', False, classes, tr, va, te,
                    lambda: deb_samples, mdir, run_records, summary_rows,
                    model_name='microsoft/deberta-v3-base', lr_enc=1.5e-5,
                    fp16=False, grad_ckpt=True)
        # simple prob ensemble with roberta B (reads saved preds -> works on skip too)
        rb_t = pd.read_csv(mdir / 'preds_B_past_future_test.csv')
        rb_v = pd.read_csv(mdir / 'preds_B_past_future_val.csv')
        db_t = pd.read_csv(mdir / 'preds_B_deberta_test.csv')
        db_v = pd.read_csv(mdir / 'preds_B_deberta_val.csv')
        pcols = [f'p_{c}' for c in classes]
        l2i = {c: i for i, c in enumerate(classes)}
        ids_t = rb_t.set_index('utterance_id').index
        ids_v = rb_v.set_index('utterance_id').index
        P1t = rb_t.set_index('utterance_id')[pcols].reindex(ids_t).fillna(0).values
        P2t = db_t.set_index('utterance_id')[pcols].reindex(ids_t).fillna(0).values
        P1v = rb_v.set_index('utterance_id')[pcols].reindex(ids_v).fillna(0).values
        P2v = db_v.set_index('utterance_id')[pcols].reindex(ids_v).fillna(0).values
        yv = rb_v.set_index('utterance_id').loc[ids_v, 'true_label'].map(l2i).values
        yt = rb_t.set_index('utterance_id').loc[ids_t, 'true_label'].map(l2i).values
        best_a, best_w = 0.5, -1
        for a in np.arange(0, 1.01, 0.1):
            w = f1_score(yv, (a * P1v + (1 - a) * P2v).argmax(1), average='weighted')
            if w > best_w: best_w, best_a = w, a
        pt = (best_a * P1t + (1 - best_a) * P2t).argmax(1)
        emet = dict(acc=accuracy_score(yt, pt),
                    wf1=f1_score(yt, pt, average='weighted'),
                    macroF1=f1_score(yt, pt, average='macro'), val_wf1=best_w,
                    train_min=0.0, peak_gb=0.0)
        ens_pdf = rb_t.copy()
        ens_pdf['pred_label'] = [classes[i] for i in pt]
        ens_pdf['is_correct'] = pt == yt
        summary_rows.append(dict(dataset=tag, run='E_ensemble_deberta', **emet,
                                 alpha=round(best_a, 2),
                                 **pair_counts(ens_pdf, tag),
                                 **rare_recalls(ens_pdf, tag)))
        log(f'[{tag}] deberta+roberta ensemble alpha={best_a:.1f} '
            f'test_wF1={emet["wf1"]:.4f}', flush=True)
        del rb_t, rb_v, db_t, db_v; gc.collect()

    # ---- pick best context among A/B by val wF1 ----
    ctx_candidates = {k: v for k, v in run_records.items()
                      if k in ('A_past_only', 'B_past_future')}
    best_ctx_run = max(ctx_candidates, key=lambda k: ctx_candidates[k][2]) \
        if ctx_candidates else None
    best_ctx_mode = ctx_candidates[best_ctx_run][1] if best_ctx_run else 'past_future'
    log(f'[{tag}] best_context={best_ctx_mode} (from {best_ctx_run})', flush=True)

    # ---- Run C: best context + EACL ----
    if 'C' in P5_RUNS:
        execute_run(tag, 'C_eacl', best_ctx_mode, True, classes, tr, va, te,
                    lambda: sample_cache[best_ctx_mode], mdir, run_records,
                    summary_rows)

    # ---- Run D: CRF on best of A/B/C (roberta runs only) ----
    if 'D' in P5_RUNS:
        crf_candidates = {k: v for k, v in run_records.items()
                          if k in ('A_past_only', 'B_past_future', 'C_eacl')}
        if not crf_candidates:
            log(f'[{tag}] no roberta runs completed — skipping CRF', flush=True)
        else:
            best_overall = max(crf_candidates, key=lambda k: crf_candidates[k][2])
            log(f'[{tag}] CRF features from best run: {best_overall} '
                f'(val_wF1={crf_candidates[best_overall][2]:.4f})', flush=True)
            met, inertia, pdf = run_crf(tag, classes, tr, va, te, best_overall,
                                        sample_cache[crf_candidates[best_overall][1]],
                                        tok, mdir)
            summary_rows.append(dict(dataset=tag, run='D_crf_biGRU', **met,
                                     crf_inertia=round(inertia, 4),
                                     **pair_counts(pdf, tag),
                                     **rare_recalls(pdf, tag)))
            del pdf; gc.collect()

    del tr, va, te, sample_cache; gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()

# ---------------- final report ----------------
sdf = pd.DataFrame(summary_rows)
print('\n================ PHASE 5 SUMMARY ================')
show_cols = ['dataset', 'run', 'acc', 'wf1', 'macroF1', 'val_wf1',
             'train_min', 'peak_gb']
extra = [c for c in sdf.columns if c not in show_cols]
print(sdf[show_cols + [c for c in extra if '->' in c or 'recall' in c or c in ('crf_inertia','alpha')]].to_string(index=False))
sdf.to_csv(P5 / 'phase5_summary.csv', index=False)
persist(P5 / 'phase5_summary.csv')

# delta vs phase1 baseline
print('\n--- delta wF1 vs Phase-1 baseline ---')
for tag in P5_DATASETS:
    sub = sdf[sdf.dataset == tag]
    base = BASE_WF1.get(tag, PHASE1_WF1[tag])
    for _, r in sub.iterrows():
        print(f'  {tag} {r["run"]:>18s}: wF1={r["wf1"]:.4f} '
              f'(delta {r["wf1"] - base:+.4f})')
print('\nDONE.')
