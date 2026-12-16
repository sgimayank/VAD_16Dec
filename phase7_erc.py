#!/usr/bin/env python3
"""
Phase 7 — Clean Context ERC: cls+target span pooling + R-Drop + Multi-Sample
Dropout on roberta-large, plus optional Prompt-MLM Verbalizer head.

WLP + delta pooling are DROPPED (Phase-4 null; cost -0.013 wF1 on base in
Phase 6). This is the "clean" high-signal recipe.

Heads (env P7_HEAD = 'clean' | 'verbalizer' | 'both', run clean FIRST):
  clean     : concat(h_cls, mean_pool(last_hidden, target_mask)) ->
              Linear(2D,256)->LN->GELU->Multi-Sample-Dropout(5)->Linear(C)
  verbalizer: past_future window + cloze suffix "Overall, <spk> feels <mask>."
              -> pretrained RoBERTa MLM lm_head logits at <mask>, averaged
              over 1-2 word verbalizers per emotion class.

Both heads: R-Drop (alpha=1.0, symmetric KL in fp32) + CE.

Datasets (env P7_DATASETS = 'meld,iemocap'):
  meld    : official train/dev/test (dialogue-disjoint), character names.
  iemocap : SESSION-DISJOINT split Train=S1-3 / Val=S4 / Test=S5 (fixes the
            Phase-5 random-same-dialogue val leak), [SELF]/[OTHER] tags.
            Needs the transcript tar: Drive paths -> P7_IEMO_URL ->
            P7_IEMO_LINK (gdown share link) -> built-in gdown IDs.

Model (env P7_MODEL, default roberta-large): T4-safe fp16 + grad
checkpointing + bs=4 x accum=8 + lr=1e-5 + LLRD=0.95 + early stop on val.

Env: P7_HEAD, P7_DATASETS, P7_MODEL, P7_SPK (auto|names|relative),
     P7_OUT, P7_MIRROR, P7_IEMO_URL, P7_IEMO_LINK.
Drive mirror auto-OFF without Drive -> safe on any fresh Colab instance.
"""
import os, re, json, time, random, pickle, shutil, tarfile, urllib.request, warnings
from datetime import datetime
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModel, AutoModelForMaskedLM,
                          get_linear_schedule_with_warmup)
from transformers.utils import logging as hf_logging
from sklearn.metrics import f1_score, accuracy_score

hf_logging.set_verbosity_error()
warnings.filterwarnings('ignore')

# ---------------- config ----------------
SEED = int(os.environ.get('P7_SEED', '42'))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE, '|',
      torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', flush=True)

OUT = Path(os.environ.get('P7_OUT', '/content/outputs'))
WIN = OUT / 'win_victory'
P7 = WIN / 'phase7'
P7.mkdir(parents=True, exist_ok=True)

MIRROR = Path(os.environ.get('P7_MIRROR', '/content/drive/MyDrive/p7_artifacts'))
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
log(f'mirror={"ON -> " + str(MIRROR) if MIRROR_ON else "OFF (fresh instance OK)"}')

P7_HEAD = os.environ.get('P7_HEAD', 'clean')          # clean|verbalizer|both
P7_DATASETS = [d.strip() for d in os.environ.get('P7_DATASETS', 'meld,iemocap').split(',') if d.strip()]
P7_MODEL = os.environ.get('P7_MODEL', 'roberta-large')
P7_SPK = os.environ.get('P7_SPK', 'auto')             # auto|names|relative
P7_LC = os.environ.get('P7_LAYER_CONCAT', '0') in ('1', 'true', 'True')   # arm 7c
P7_CW = os.environ.get('P7_CW', 'none')               # arm 7d: none|invsqrt|invfreq
P7_PREFIX = os.environ.get('P7_PREFIX', '').strip('_')  # optional run-name prefix, e.g. final_three_seed_run
assert P7_HEAD in ('clean', 'verbalizer', 'both')
assert P7_SPK in ('auto', 'names', 'relative')
assert P7_CW in ('none', 'invsqrt', 'invfreq')
if P7_LC and P7_HEAD != 'clean':
    print('[warn] P7_LAYER_CONCAT only applies to the clean head', flush=True)

MAX_LEN = 384
PAST_K, FUT_K = 4, 2
FT_EPOCHS, FT_PATIENCE = 6, 2
EVAL_BS = 32
RDROP_ALPHA = 1.0
WD, WARMUP_FRAC = 0.01, 0.10
LLRD_DECAY = 0.95
MSD_K = 5                                             # multi-sample dropout branches

IEM_CLASSES = ['happy', 'sad', 'neutral', 'angry', 'excited', 'frustrated']
MELD_CLASSES = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
IEM_LABEL_MAP = {
    'neutral': 'neutral', 'anger': 'angry', 'frustration': 'frustrated',
    'sadness': 'sad', 'happiness': 'happy', 'excited': 'excited',
}
# verbalizer phrases per class (single BPE tokens preferred; multi-token skipped)
VERBALIZERS = {
    'iemocap': {
        'happy': [' happy', ' glad'], 'sad': [' sad', ' upset'],
        'neutral': [' neutral', ' calm'], 'angry': [' angry', ' furious'],
        'excited': [' excited', ' thrilled'], 'frustrated': [' frustrated', ' annoyed'],
    },
    'meld': {
        'anger': [' angry', ' furious'], 'disgust': [' disgusted', ' gross'],
        'fear': [' afraid', ' scared'], 'joy': [' happy', ' joyful'],
        'neutral': [' neutral', ' calm'], 'sadness': [' sad', ' upset'],
        'surprise': [' surprised', ' shocked'],
    },
}
REF_ROWS = {
    'meld': [
        dict(run='ref_phase1_baseline', acc=0.6391, wf1=0.6297, macroF1=0.4526),
        dict(run='ref_phase5_B_past_future', acc=0.6490, wf1=0.6414, macroF1=0.4675),
        dict(run='ref_phase6_ensemble', acc=0.6632, wf1=0.6589, macroF1=0.4990),
    ],
    'iemocap': [
        dict(run='ref_phase1_baseline', acc=0.5549, wf1=0.5515, macroF1=0.5371),
        dict(run='ref_phase5_B_past_future', acc=0.6689, wf1=0.6666, macroF1=0.6510),
    ],
}

# ---------------- IEMOCAP loading (session-disjoint) ----------------
IEM_TAR_CANDIDATES = ['/content/iemocap_text_audio.tar.gz', '/content/iemocap_audio.tar.gz']
IEM_DRIVE_IDS = ['1SEmJYIyRaowZ03x8X4uHcdBPYsAcjxhJ',
                 '1Qa9sM7RTJxveBUmCygjb4TnAM39_xwV5',
                 '1s1S6phAeJfNdAwglV8TSSCIafdwIAY6m']
EMOTIONS_JSON_URL = ('https://raw.githubusercontent.com/tae898/multimodal-datasets'
                     '/main/IEMOCAP/emotions.json')
UTT_RE = re.compile(r'^(Ses\d+[MF])_(.+)_([MF])(\d+)$')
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
            log(f'using Drive tar: {c}')
            return c
    url = os.environ.get('P7_IEMO_URL')
    if url and not url.startswith('http'):
        log(f'[iemocap] P7_IEMO_URL looks unset/invalid ({url[:30]}...) — ignoring')
        url = None
    if url:
        dest = Path('/content/iemocap_text_audio.tar.gz')
        log(f'downloading IEMOCAP tar from P7_IEMO_URL ...')
        urllib.request.urlretrieve(url, dest)
        if dest.exists() and dest.stat().st_size > 1e9:
            return dest
    link = os.environ.get('P7_IEMO_LINK')
    links = ([link] if link else []) + IEM_DRIVE_IDS
    for lk in links:
        try:
            import gdown
            dest = Path('/content/iemocap_text_audio.tar.gz')
            if 'drive.google' in lk:
                gdown.download(url=lk, output=str(dest), quiet=True)
            else:
                gdown.download(id=lk, output=str(dest), quiet=True)
            if dest.exists() and dest.stat().st_size > 1e9:
                return dest
        except Exception as e:
            log(f'  tar download attempt failed: {e}')
    raise SystemExit('IEMOCAP tar not found — set P7_IEMO_URL or P7_IEMO_LINK '
                     '(Drive share link), or place tar in Drive/DatabaseSource/')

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
    """uid -> (dlg_id, sort_key, speaker_letter). Transcript file order when
    files are per-dialogue; else utt-id fallback."""
    uids = set(df.utterance_id)
    cache = Path('/content/iemocap_dialog_order_v3.json')
    if cache.exists():
        omap = json.load(open(cache))
    else:
        omap = {}
        raw = Path('/content/iemocap_transcripts_txt')
        files = [p for p in sorted(raw.rglob('*.txt'))
                 if 'transcription' in str(p).lower()]
        single = 0; total = 0
        parsed = {}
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
        log(f'IEMOCAP transcript files: {total} files, {frac:.0%} single-dialogue '
            f'-> {"file-order" if frac > 0.8 else "id-fallback"}')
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
            struct[uid] = (dlg, float(nfiles * 100000 + num), spk_letter)
    return struct

def load_iemocap():
    """Session-disjoint split: Train=S1-3, Val=S4, Test=S5.
    Context pools: train->S1-3, val->S1-4, test->S5 (text only, no labels)."""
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
            rows.append(dict(utterance_id=uid, text=trans.get(uid, ''),
                             true_label=lab))
    df = pd.DataFrame(rows)
    cov = (df.text.str.len() > 0).mean()
    assert cov > 0.95, f'IEMOCAP transcript coverage {cov:.1%} < 95%'
    struct = iemocap_structure(df)
    df['dlg_id'] = df.utterance_id.map(lambda u: struct[u][0])
    df['sort_key'] = df.utterance_id.map(lambda u: struct[u][1])
    df['speaker_tag'] = df.utterance_id.map(lambda u: struct[u][2])
    df['session'] = df.utterance_id.str[:5]                # 'Ses01'..'Ses05'
    tr = df[df.session.isin(['Ses01', 'Ses02', 'Ses03'])]
    va = df[df.session == 'Ses04']
    te = df[df.session == 'Ses05']
    tr, va, te = [finish_structure(d) for d in (tr, va, te)]
    pool_trva = finish_structure(df[df.session.isin(
        ['Ses01', 'Ses02', 'Ses03', 'Ses04'])])
    ctx_map = {'train': tr, 'val': pool_trva, 'test': te}
    print(f'IEMOCAP session-split: train={len(tr)} (S1-3) val={len(va)} (S4) '
          f'test={len(te)} (S5) dialogues={df.dlg_id.nunique()}', flush=True)
    return (tr.reset_index(drop=True), va.reset_index(drop=True),
            te.reset_index(drop=True), ctx_map)

# ---------------- MELD loading ----------------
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
    ctx_map = {'train': tr, 'val': va, 'test': te}
    print(f'MELD: train={len(tr)} val={len(va)} test={len(te)} '
          f'dialogues={tr.dlg_id.nunique() + va.dlg_id.nunique() + te.dlg_id.nunique()}',
          flush=True)
    return (tr.reset_index(drop=True), va.reset_index(drop=True),
            te.reset_index(drop=True), ctx_map)

def finish_structure(df):
    df = df.sort_values(['dlg_id', 'sort_key']).reset_index(drop=True)
    df['turn_idx'] = df.groupby('dlg_id').cumcount()
    prev = df.groupby('dlg_id')['speaker_tag'].shift()
    df['spk_changed'] = (df['speaker_tag'] != prev).astype(int)
    df.loc[df['turn_idx'] == 0, 'spk_changed'] = 0
    return df

# ---------------- sample assembly (3 masks + speaker mode) ----------------
def _role_of(turn_spk, tgt_spk):
    return 'self' if turn_spk == tgt_spk else 'other'

def build_samples_for_split(df_target, ctx_df, tok, spk_mode):
    tcache = {}
    def turn_ids(r, role):
        key = (r.utterance_id, None if spk_mode == 'names' else role)
        if key not in tcache:
            if spk_mode == 'relative':
                lab = 'SELF' if role in ('self', 'target') else 'OTHER'
                txt = f'{lab}: {r.text}'
            else:
                txt = f'{r.speaker_tag}: {r.text}'
            tcache[key] = tok(txt, add_special_tokens=False)['input_ids']
        return tcache[key]
    dlg_turns = {d: list(g.itertuples())
                 for d, g in ctx_df.groupby('dlg_id', sort=False)}
    for d in dlg_turns:
        dlg_turns[d].sort(key=lambda r: r.sort_key)
    dlg_pos = {d: {r.utterance_id: i for i, r in enumerate(ts)}
               for d, ts in dlg_turns.items()}
    out = []
    for r in df_target.itertuples():
        ts = dlg_turns.get(r.dlg_id)
        i = dlg_pos.get(r.dlg_id, {}).get(r.utterance_id)
        if ts is None or i is None:
            past, fut, tgt = [], [], None
        else:
            past = ts[max(0, i - 50):i]
            fut = ts[i + 1:i + 51]
            tgt = ts[i]
        out.append(assemble_v2(r, tgt, past, fut, turn_ids, tok, spk_mode))
    return out

def assemble_v2(r, tgt_row, past_rows, fut_rows, turn_ids, tok, spk_mode):
    bos, sep, eos = tok.bos_token_id, tok.sep_token_id, tok.eos_token_id
    BUD = MAX_LEN - 2
    if tgt_row is not None:
        tids = turn_ids(tgt_row, 'target')[:BUD]
    else:
        tids = turn_ids(r, 'target')[:BUD]
    tgt_seg = tok('[TARGET]', add_special_tokens=False)['input_ids'] + tids
    pcand = []
    for t in past_rows[-(PAST_K + 6):]:
        role = _role_of(t.speaker_tag, r.speaker_tag)
        pcand.append((turn_ids(t, role), role == 'self'))
    fcand = []
    for t in fut_rows[:(FUT_K + 6)]:
        role = _role_of(t.speaker_tag, r.speaker_tag)
        fcand.append((turn_ids(t, role), role == 'self'))
    pa = tok('[PAST]', add_special_tokens=False)['input_ids']
    fa = tok('[FUTURE]', add_special_tokens=False)['input_ids']
    used = len(tgt_seg) + 1 + len(pa) + len(fa)
    chosen_p = []
    for ids, is_self in reversed(pcand[-PAST_K:]):
        c = len(ids) + 1
        if used + c <= BUD:
            chosen_p.insert(0, (ids, is_self)); used += c
    chosen_f = []
    for ids, is_self in fcand[:FUT_K]:
        c = len(ids) + 1
        if used + c <= BUD:
            chosen_f.append((ids, is_self)); used += c
    seq = [bos]; tmask = [0]; smask = [0]; omask = [0]
    def add(ids, role):
        seq.extend(ids)
        tmask.extend([1 if role == 't' else 0] * len(ids))
        smask.extend([1 if role == 's' else 0] * len(ids))
        omask.extend([1 if role == 'o' else 0] * len(ids))
    first = True
    for ids, is_self in chosen_p:
        if first:
            add(pa, 'x'); first = False
        add(ids, 's' if is_self else 'o')
        add([sep], 'x')
    add(tgt_seg, 't'); add([sep], 'x')
    first = True
    for ids, is_self in chosen_f:
        if first:
            add(fa, 'x'); first = False
        add(ids, 's' if is_self else 'o')
        add([sep], 'x')
    add([eos], 'x')
    return seq, tmask, smask, omask

def get_samples(tag, tok, splits, ctx_map, spk_mode, head):
    # base rows are head-agnostic (verbalizer suffix added later) -> share cache
    ck = WIN / 'p7_cache' / f'{tag}_{spk_mode}.pkl'
    if ck.exists():
        return pickle.load(open(ck, 'rb'))
    out = {}
    for name in ['train', 'val', 'test']:
        out[name] = build_samples_for_split(splits[name], ctx_map[name], tok, spk_mode)
        log(f'  [{tag}/{spk_mode}] tokenized {name}: {len(out[name])} seqs')
    ck.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(ck, 'wb'))
    persist(ck)
    return out

# ---------------- datasets / collate ----------------
class P7Dataset(Dataset):
    def __init__(self, rows, y=None):
        self.rows, self.y = rows, y
        self.n = len(rows)
    def __len__(self): return self.n
    def __getitem__(self, i):
        r = self.rows[i]
        b = dict(ids=r[0], tmask=r[1], smask=r[2], omask=r[3])
        if len(r) > 4:
            b['mask_pos'] = int(r[4])
        if self.y is not None:
            b['label'] = int(self.y[i])
        return b

def collate_p7(batch, pad_id):
    L = max(len(b['ids']) for b in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    msk = torch.zeros((B, L), dtype=torch.long)
    tm = torch.zeros((B, L), dtype=torch.float)
    sm = torch.zeros((B, L), dtype=torch.float)
    om = torch.zeros((B, L), dtype=torch.float)
    mpos = torch.zeros(B, dtype=torch.long)
    has_mpos = 'mask_pos' in batch[0]
    for i, b in enumerate(batch):
        l = len(b['ids'])
        ids[i, :l] = torch.tensor(b['ids'])
        msk[i, :l] = 1
        tm[i, :l] = torch.tensor(b['tmask'], dtype=torch.float)
        sm[i, :l] = torch.tensor(b['smask'], dtype=torch.float)
        om[i, :l] = torch.tensor(b['omask'], dtype=torch.float)
        if has_mpos:
            mpos[i] = b['mask_pos']
    out = (ids, msk, tm, sm, om, mpos) if has_mpos else (ids, msk, tm, sm, om)
    if 'label' in batch[0]:
        out += (torch.tensor([b['label'] for b in batch], dtype=torch.long),)
    return out

# ---------------- models ----------------
def mean_pool(h, m):
    m = m.unsqueeze(-1)
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)

class CleanModel(nn.Module):
    """cls+target span pooling + multi-sample dropout head.

    layer_concat=True (arm 7c): instead of last-layer CLS only, concat the
    CLS vectors of the LAST 4 hidden layers (tvconcat transplant — layer
    diversity as input features rather than mixed/selected). Target-span
    pooling stays on the last layer so only one variable changes."""
    def __init__(self, model_name, ncls, msd=MSD_K, layer_concat=False):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(model_name,
                                                     attn_implementation='sdpa')
        except Exception:
            self.encoder = AutoModel.from_pretrained(model_name)
        D = self.encoder.config.hidden_size
        self.layer_concat = layer_concat
        in_dim = (4 * D + D) if layer_concat else (2 * D)
        self.trunk = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU())
        self.drop = nn.Dropout(0.3)
        self.cls = nn.Linear(256, ncls)
        self.msd = msd
    def forward(self, ids, mask, tmask, smask, omask):
        if self.layer_concat:
            out = self.encoder(input_ids=ids, attention_mask=mask,
                               output_hidden_states=True)
            H = out.last_hidden_state
            cls_cat = torch.cat([out.hidden_states[-k][:, 0]
                                 for k in (4, 3, 2, 1)], -1)   # last 4 layers
            z = torch.cat([cls_cat, mean_pool(H, tmask)], -1)
        else:
            H = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            z = torch.cat([H[:, 0], mean_pool(H, tmask)], -1)
        h = self.trunk(z)
        if self.training and self.msd > 1:
            logits = torch.stack([self.cls(self.drop(h))
                                  for _ in range(self.msd)]).mean(0)
        else:
            logits = self.cls(self.drop(h))
        return logits

class VerbalizerModel(nn.Module):
    """Cloze prompt -> pretrained MLM lm_head -> per-class verbalizer logits."""
    def __init__(self, model_name):
        super().__init__()
        try:
            self.encoder = AutoModelForMaskedLM.from_pretrained(
                model_name, attn_implementation='sdpa')
        except Exception:
            self.encoder = AutoModelForMaskedLM.from_pretrained(model_name)
        self._tok_list = None
    def set_token_lists(self, tok_list):
        dev = next(self.parameters()).device
        self._tok_list = [t.to(dev) for t in tok_list]
    def forward(self, ids, mask, mask_pos):
        out = self.encoder(input_ids=ids, attention_mask=mask).logits  # (B,T,V)
        B = ids.size(0)
        lg = out[torch.arange(B, device=ids.device), mask_pos].float()  # (B,V)
        return torch.stack(
            [lg.index_select(1, t).mean(1) for t in self._tok_list], 1)

def build_verbalizer_ids(tok, classes, tag):
    """Encode verbalizer phrases -> per-class list of single-token ids."""
    out = []
    for c in classes:
        ids = []
        for ph in VERBALIZERS[tag].get(c, [f' {c}']):
            e = tok(ph, add_special_tokens=False)['input_ids']
            if len(e) == 1:
                ids.append(e[0])
            else:
                log(f'  [verbalizer] "{ph}" -> {len(e)} tokens, skipped')
        if not ids:
            e = tok(f' {c}', add_special_tokens=False)['input_ids']
            ids = e[:1]
        out.append(sorted(set(ids)))
    return out

def make_verbalizer_rows(clean_rows, split_df, tok, lab_fn):
    """Extend clean rows with cloze suffix; returns (ids_ext, mask_pos) tuples."""
    eos = tok.eos_token_id
    mask_id = tok.mask_token_id
    out = []
    for i, (ids, tm, sm, om) in enumerate(clean_rows):
        lab = lab_fn(split_df.iloc[i])
        pre = tok(f'Overall, {lab} feels', add_special_tokens=False)['input_ids']
        dot = tok('.', add_special_tokens=False)['input_ids']
        base = ids[:-1] if ids and ids[-1] == eos else ids       # drop trailing eos
        ext = base + pre + [mask_id] + dot + [eos]
        mpos = len(base) + len(pre)
        # 5-tuple matching (ids, tmask, smask, omask, mask_pos); masks unused
        z = [0] * len(ext)
        out.append((ext, z, z, z, mpos))
    return out

def run_label(head, model_name):
    """seed/variant-aware run name: default seed 42 + plain arch keeps legacy
    filenames so existing artifacts stay valid; variants and other seeds get
    suffixes."""
    base = f'{head}_{"large" if "large" in model_name else "base"}'
    if head == 'clean':
        if P7_LC:
            base += '_lc'
        if P7_CW != 'none':
            base += '_cw'
    name = base if SEED == 42 else f'{base}_s{SEED}'
    return f'{P7_PREFIX}_{name}' if P7_PREFIX else name

# ---------------- optimizer ----------------
def find_layer_list(model, max_depth=5):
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

def build_optimizer(model, lr_enc, head_params):
    enc = model.encoder
    llrd = 'large' in getattr(model, '_model_name', '')
    if llrd:
        _, _, layers = find_layer_list(enc)
        L = len(layers)
        groups = []
        emb = getattr(enc, 'embeddings', None)
        if emb is None:
            # MLM wrapper (verbalizer): embeddings nested one level down,
            # e.g. enc.roberta.embeddings — without this they land in the
            # catch-all group at full lr instead of the LLRD-decayed rate
            for sub in enc.children():
                cand = getattr(sub, 'embeddings', None)
                if cand is not None:
                    emb = cand
                    break
        if emb is not None:
            groups.append({'params': list(emb.parameters()),
                           'lr': lr_enc * (LLRD_DECAY ** L)})
        for i, layer in enumerate(layers):
            groups.append({'params': list(layer.parameters()),
                           'lr': lr_enc * (LLRD_DECAY ** (L - 1 - i))})
        used = {id(p) for g in groups for p in g['params']}
        rest = [p for p in enc.parameters() if id(p) not in used]
        if rest:
            groups.append({'params': rest, 'lr': lr_enc})
    else:
        groups = [{'params': list(enc.parameters()), 'lr': lr_enc}]
    if head_params:
        groups.append({'params': head_params, 'lr': 1e-4})
    return torch.optim.AdamW(groups, weight_decay=WD)

# ---------------- training ----------------
def run_finetune(tag, head, model_name, tr, va, te, samples, classes, l2i,
                 verb_tok_lists=None):
    (P7 / tag).mkdir(parents=True, exist_ok=True)   # ckpt/preds/summary target
    ncls = len(classes)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if DEVICE == 'cuda':
        torch.cuda.manual_seed_all(SEED)
    tok = AutoTokenizer.from_pretrained(model_name)
    if head == 'clean':
        model = CleanModel(model_name, ncls, layer_concat=P7_LC).to(DEVICE)
        model._model_name = model_name
        head_params = list(model.trunk.parameters()) + list(model.cls.parameters())
    else:
        model = VerbalizerModel(model_name).to(DEVICE)
        model._model_name = model_name
        model.set_token_lists([torch.tensor(x) for x in verb_tok_lists])
        head_params = []
    # memory-aware config: big GPUs (L4 24GB/A100) skip gradient checkpointing
    # (exact same math, ~30% faster) and use bs8 x accum4 — effective batch
    # stays 32 either way, so results are comparable across hardware.
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 2**30
               if DEVICE == 'cuda' else 0)
    bigmem = vram_gb >= 20 and os.environ.get('P7_CKPT', '0') not in ('1', 'true')
    if 'large' in model_name:
        bs, accum = (8, 4) if bigmem else (4, 8)
    else:
        bs, accum = (8, 4)
    use_ckpt = ('large' in model_name) and not bigmem
    if DEVICE == 'cuda' and use_ckpt:
        enc = model.encoder
        gc = getattr(enc, 'gradient_checkpointing_enable', None) or \
             getattr(enc, 'set_gradient_checkpointing', None)
        if gc is not None:
            try:
                gc(gradient_checkpointing_kwargs={'use_reentrant': False})
            except TypeError:
                try:
                    gc()
                except TypeError:
                    gc(True)
            try:
                enc.enable_input_require_grads()
            except Exception:
                pass
            log(f'  [{tag}/{head}] grad checkpointing ON')
    elif DEVICE == 'cuda' and 'large' in model_name:
        log(f'  [{tag}/{head}] grad checkpointing OFF (VRAM {vram_gb:.0f}GB '
            f'>= 20GB, bs={bs}x{accum})')

    pad_id = tok.pad_token_id
    ytr = tr.true_label.map(l2i).values
    lr_enc = 1e-5 if 'large' in model_name else 2e-5
    ds_tr = P7Dataset(samples['train'], ytr)
    loader = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=2,
                        collate_fn=lambda b: collate_p7(b, pad_id),
                        drop_last=False)
    opt = build_optimizer(model, lr_enc, head_params)
    opt_steps = (len(loader) + accum - 1) // accum
    total_steps = FT_EPOCHS * opt_steps
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP_FRAC * total_steps),
                                            total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE == 'cuda'))
    ce_w = None
    if P7_CW != 'none':
        freq = tr.true_label.value_counts().reindex(classes).values.astype(np.float64)
        inv = (1.0 / np.sqrt(freq)) if P7_CW == 'invsqrt' else (1.0 / freq)
        inv = inv / inv.mean()                     # normalise to mean 1.0
        ce_w = torch.tensor(inv, dtype=torch.float32, device=DEVICE)
        log(f'  [{tag}/{head}] class weights ({P7_CW}): '
            f'{ {c: round(float(w), 3) for c, w in zip(classes, inv)} }')
    ce = nn.CrossEntropyLoss(weight=ce_w)
    amp_dtype = torch.float16
    is_verb = (head == 'verbalizer')

    yva = va.true_label.map(l2i).values
    best_wf1, best_state, bad = -1.0, None, 0
    best_ep, val_curve = 0, []
    t0 = time.time()
    if DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, FT_EPOCHS + 1):
        model.train(); tot, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            if is_verb:
                ids, msk, tm, sm, om, mpos, yb = batch
                ids, msk = ids.to(DEVICE), msk.to(DEVICE)
                mpos, yb = mpos.to(DEVICE), yb.to(DEVICE)
            else:
                ids, msk, tm, sm, om, yb = batch
                ids, msk = ids.to(DEVICE), msk.to(DEVICE)
                tm, sm, om, yb = tm.to(DEVICE), sm.to(DEVICE), om.to(DEVICE), yb.to(DEVICE)
            with torch.autocast('cuda', dtype=amp_dtype,
                                enabled=(DEVICE == 'cuda')):
                if is_verb:
                    l1 = model(ids, msk, mpos)
                    l2 = model(ids, msk, mpos)
                else:
                    l1 = model(ids, msk, tm, sm, om)
                    l2 = model(ids, msk, tm, sm, om)
                loss = 0.5 * (ce(l1, yb) + ce(l2, yb))
                p1 = F.softmax(l1.float(), -1); p2 = F.softmax(l2.float(), -1)
                kl = 0.5 * (F.kl_div(p1.log(), p2, reduction='batchmean') +
                            F.kl_div(p2.log(), p1, reduction='batchmean'))
                loss = loss + RDROP_ALPHA * kl
                loss = loss / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            tot += loss.item() * accum; nb += 1
        pv = predict_df(model, samples['val'], va, classes, l2i, EVAL_BS, tok,
                        is_verb=is_verb)
        vw = f1_score(yva, pv.pred_idx.values, average='weighted')
        print(f'  [{tag}/{head}] ep{ep}/{FT_EPOCHS} loss={tot/max(nb,1):.4f} '
              f'val_wF1={vw:.4f} ({(time.time()-t0)/60:.1f}min)', flush=True)
        val_curve.append(round(float(vw), 4))
        if vw > best_wf1:
            best_wf1, best_ep, bad = vw, ep, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= FT_PATIENCE:
                log(f'  [{tag}/{head}] early stop ep{ep}')
                break
    train_sec = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if DEVICE == 'cuda' else 0.0
    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    pv_val = predict_df(model, samples['val'], va, classes, l2i, EVAL_BS, tok,
                        is_verb=is_verb)
    pv_te = predict_df(model, samples['test'], te, classes, l2i, EVAL_BS, tok,
                       is_verb=is_verb)
    run_name = run_label(head, model_name)
    ckpt = P7 / tag / f'ckpt_{run_name}.pt'
    torch.save({'head': head, 'model': model_name, 'classes': classes,
                'state': {k: v.cpu() for k, v in model.state_dict().items()}}, ckpt)
    persist(ckpt)
    yte = te.true_label.map(l2i).values
    met = dict(acc=accuracy_score(yte, pv_te.pred_idx.values),
               wf1=f1_score(yte, pv_te.pred_idx.values, average='weighted'),
               macroF1=f1_score(yte, pv_te.pred_idx.values, average='macro'),
               val_wf1=best_wf1, train_min=round(train_sec / 60, 1),
               peak_gb=round(peak_gb, 2))
    for split_name, pv in [('val', pv_val), ('test', pv_te)]:
        f = P7 / tag / f'preds_{run_name}_{split_name}.csv'
        pv.to_csv(f, index=False); persist(f)
    meta = dict(run=run_name, dataset=tag, head=head, model=model_name,
                seed=SEED, layer_concat=bool(P7_LC), cw=P7_CW,
                bs=bs, accum=accum, grad_ckpt=bool(use_ckpt),
                epochs_ran=len(val_curve), best_epoch=best_ep,
                val_curve=val_curve, test_metrics=met,
                gpu=(torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'),
                finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    mf = P7 / tag / f'meta_{run_name}.json'
    json.dump(meta, open(mf, 'w'), indent=1); persist(mf)
    log(f'  [{tag}/{run_name}] TEST acc={met["acc"]:.4f} wF1={met["wf1"]:.4f} '
        f'macroF1={met["macroF1"]:.4f} | val_wF1={best_wf1:.4f} '
        f'({train_sec/60:.1f}min peak={peak_gb:.1f}GB)', flush=True)
    del model, opt, sched, loader, ds_tr
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return met, pv_val, pv_te

# ---------------- inference ----------------
def predict_df(model, rows, df, classes, l2i, bs, tok, is_verb=False):
    ds = P7Dataset(rows)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2,
                        collate_fn=lambda b: collate_p7(b, tok.pad_token_id))
    model.eval()
    probs_all = []
    with torch.no_grad():
        for batch in loader:
            if is_verb:
                ids, msk, tm, sm, om, mpos = batch
                ids, msk = ids.to(DEVICE), msk.to(DEVICE)
                mpos = mpos.to(DEVICE)
            else:
                ids, msk, tm, sm, om = batch
                ids, msk = ids.to(DEVICE), msk.to(DEVICE)
                tm = tm.to(DEVICE)
            with torch.autocast('cuda', dtype=torch.float16,
                                enabled=(DEVICE == 'cuda')):
                if is_verb:
                    logits = model(ids, msk, mpos)
                else:
                    logits = model(ids, msk, tm, sm, om)
            probs_all.append(F.softmax(logits.float(), -1).cpu())
    probs = torch.cat(probs_all).numpy()
    pred_idx = probs.argmax(1)
    out = df[['utterance_id', 'true_label']].copy().reset_index(drop=True)
    out['pred_idx'] = pred_idx
    out['pred_label'] = [classes[i] for i in pred_idx]
    for ci, c in enumerate(classes):
        out[f'prob_{c}'] = probs[:, ci]
    return out

# ---------------- post-hoc ----------------
def probs_matrix(pv, classes):
    return pv[[f'prob_{c}' for c in classes]].values

def wmetrics(y_idx, pred_idx):
    return dict(acc=accuracy_score(y_idx, pred_idx),
                wf1=f1_score(y_idx, pred_idx, average='weighted'),
                macroF1=f1_score(y_idx, pred_idx, average='macro'))

def posthoc(tag, run_names, va, te, classes, l2i, tr):
    yva = va.true_label.map(l2i).values
    yte = te.true_label.map(l2i).values
    pv = {}
    for rn in run_names:
        fv = P7 / tag / f'preds_{rn}_val.csv'
        ft = P7 / tag / f'preds_{rn}_test.csv'
        if fv.exists() and ft.exists():
            pv[rn] = (pd.read_csv(fv), pd.read_csv(ft))
    if not pv:
        return []
    prior = tr.true_label.map(l2i).value_counts().reindex(
        range(len(classes)), fill_value=0).values
    prior = prior / prior.sum()
    logprior = np.log(np.clip(prior, 1e-8, 1.0))
    rows = []
    singles = {}
    for rn, (pvv, pvt) in pv.items():
        singles[rn] = pvv
        rows.append(dict(run=rn, variant='single', **wmetrics(yte, pvt.pred_idx.values)))
    # pair ensembles on val wF1
    rns = list(singles)
    best_ens, best_vw = None, -1
    if len(rns) >= 2:
        for i in range(len(rns)):
            for j in range(i + 1, len(rns)):
                for w in [0.3, 0.4, 0.5, 0.6, 0.7]:
                    m = sum([w * probs_matrix(singles[rns[i]], classes),
                             (1 - w) * probs_matrix(singles[rns[j]], classes)])
                    vw = f1_score(yva, m.argmax(1), average='weighted')
                    if vw > best_vw:
                        best_vw, best_ens = vw, (rns[i], rns[j], w)
        if best_ens:
            a, b, w = best_ens
            name = f'{a}+{b}@{w}'
            pv_te_mix = w * probs_matrix(pv[a][1], classes) + \
                       (1 - w) * probs_matrix(pv[b][1], classes)
            rows.append(dict(run=name, variant='ensemble',
                             **wmetrics(yte, pv_te_mix.argmax(1))))
            log(f'  [{tag}] best ensemble: {name} val_wF1={best_vw:.4f}')
    # temp + prior adjust on best single
    if rns:
        best_rn = max(rns, key=lambda r: f1_score(
            yva, singles[r].pred_idx.values, average='weighted'))
        lp_va = np.log(np.clip(probs_matrix(singles[best_rn], classes), 1e-9, 1))
        cache = {}
        for T in [0.8, 1.0, 1.25]:
            for tau in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]:
                pred = (lp_va / T - tau * logprior).argmax(1)
                cache[(T, tau)] = (f1_score(yva, pred, average='weighted'),
                                   f1_score(yva, pred, average='macro'))
        bw = max(cache, key=lambda k: cache[k][0])
        bm = max(cache, key=lambda k: cache[k][1])
        lp_te = np.log(np.clip(probs_matrix(pv[best_rn][1], classes), 1e-9, 1))
        for sel, cfg in [('adj_wf1', bw), ('adj_macroF1', bm)]:
            T, tau = cfg
            pred = (lp_te / T - tau * logprior).argmax(1)
            rows.append(dict(run=f'{best_rn}+{sel}', variant='posthoc',
                             T=T, tau=tau, **wmetrics(yte, pred)))
    return rows

# ---------------- main ----------------
def main():
    log('=' * 72)
    log('PHASE 7 — Clean Context ERC: cls+target+R-Drop(+MSD) / MLM verbalizer')
    log(f'head={P7_HEAD} datasets={P7_DATASETS} model={P7_MODEL} spk={P7_SPK}')
    log('=' * 72)

    heads = {'clean', 'verbalizer'} if P7_HEAD == 'both' else {P7_HEAD}
    summary = []

    for ds in P7_DATASETS:
        if ds == 'iemocap':
            try:
                tr, va, te, ctx_map = load_iemocap()
            except SystemExit as e:
                log(f'[iemocap] SKIPPED: {e}')
                continue
            except Exception as e:
                log(f'[iemocap] SKIPPED after load failure ({type(e).__name__}: {e}) '
                    f'— fix tar access and re-run; completed datasets are unaffected '
                    f'and will be skipped on re-run')
                continue
            spk_mode = 'relative' if P7_SPK == 'auto' else P7_SPK
        elif ds == 'meld':
            tr, va, te, ctx_map = load_meld()
            spk_mode = 'names' if P7_SPK == 'auto' else P7_SPK
        else:
            log(f'unknown dataset {ds}, skipping'); continue
        classes = sorted(tr.true_label.unique())
        l2i = {c: i for i, c in enumerate(classes)}
        log(f'[{ds}] classes={classes} spk_mode={spk_mode}')
        splits = {'train': tr, 'val': va, 'test': te}
        tag = ds

        tok0 = AutoTokenizer.from_pretrained(P7_MODEL)
        run_names = []
        for head in sorted(heads):
            samples = get_samples(tag, tok0, splits, ctx_map, spk_mode, head)
            run_name = run_label(head, P7_MODEL)
            preds_exist = all((P7 / tag / f'preds_{run_name}_{s}.csv').exists()
                              for s in ['val', 'test'])
            if preds_exist:
                log(f'[{tag}/{run_name}] artifacts found — skipping')
            else:
                if head == 'clean':
                    met, _, _ = run_finetune(tag, 'clean', P7_MODEL, tr, va, te,
                                             samples, classes, l2i)
                else:
                    verb_lists = build_verbalizer_ids(tok0, classes, tag)
                    log(f'[{tag}/verbalizer] class token ids: {verb_lists}')
                    # verbalizer rows: extend clean-format rows with cloze suffix
                    vrows = {}
                    for sn in ['train', 'val', 'test']:
                        vrows[sn] = make_verbalizer_rows(
                            samples[sn], splits[sn], tok0,
                            lambda row: ('SELF' if spk_mode == 'relative'
                                         else row.speaker_tag))
                        log(f'  [{tag}/verbalizer] built {sn}: {len(vrows[sn])} seqs')
                    met, _, _ = run_finetune(tag, 'verbalizer', P7_MODEL, tr, va, te,
                                             vrows, classes, l2i,
                                             verb_tok_lists=verb_lists)
                summary.append(dict(dataset=tag, run=run_name, **met))
            run_names.append(run_name)

        rows = posthoc(tag, run_names, va, te, classes, l2i, tr)
        for r in rows:
            summary.append(dict(dataset=tag, **r))

        # per-dataset report
        print('\n' + '=' * 90)
        print(f'PHASE 7 SUMMARY — {tag.upper()} (test n={len(te)})')
        print('=' * 90)
        print(f'{"run":40s} {"acc":>7s} {"wF1":>7s} {"macroF1":>8s}')
        print('-' * 62)
        for r in REF_ROWS.get(tag, []):
            print(f'{r["run"]:40s} {r["acc"]:7.4f} {r["wf1"]:7.4f} {r["macroF1"]:8.4f}')
        for r in summary:
            if r.get('dataset') == tag and 'wf1' in r:
                extra = f' T={r["T"]} tau={r["tau"]}' if 'T' in r else ''
                print(f'{r["run"]:40s} {r.get("acc", float("nan")):7.4f} '
                      f'{r.get("wf1", float("nan")):7.4f} '
                      f'{r.get("macroF1", float("nan")):8.4f}{extra}')
        sdf = pd.DataFrame([r for r in summary if r.get('dataset') == tag])
        sdf.to_csv(P7 / tag / 'phase7_summary.csv', index=False)
        persist(P7 / tag / 'phase7_summary.csv')

    log('DONE.')

if __name__ == '__main__':
    main()
