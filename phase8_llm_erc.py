#!/usr/bin/env python3
"""
Phase 8 — QLoRA/BF16-LoRA 7B causal LLM for text-only ERC (A100 instance).

InstructERC-style lever: Qwen2.5-7B-Instruct fine-tuned with 4-bit QLoRA
(USE_4BIT=True) or full-BF16 LoRA (USE_4BIT=False — fits in ~20GB on A100
and trains faster without dequant overhead). Expected upside +3-5 wF1 over
roberta-large encoders per InstructERC-type results.

Method: classification-by-verbalizer. Single batched forward pass, first-
token logits over the emotion label words (verified distinct in Qwen2.5's
tokenizer) — no model.generate(). Training uses completion-only causal-LM
loss (prompt masked with -100).

Datasets (env P8_DATASETS = 'meld,iemocap'):
  meld    : official train/dev/test, character names.
  iemocap : SESSION-DISJOINT Train=S1-3 / Val=S4 / Test=S5, SELF/OTHER
            relative speaker labels. Needs transcript tar.

Post-hoc: temperature-scaled cross-architecture ensemble with any Phase-7
encoder preds found (roberta-large clean/verbalizer), plus per-dataset
error diagnostics (happy->excited, frustrated->angry / fear,disgust recall).

Env: P8_DATASETS, P8_MODEL (Qwen/Qwen2.5-7B-Instruct), P8_SPK, P8_OUT,
     P8_MIRROR, P8_IEMO_URL, P8_IEMO_LINK, P8_EPOCHS (4), P8_BS (8),
     P8_ACCUM (4), P8_LR (1.5e-4), P8_MAXLEN (1024), P8_PAST_K (6),
     P8_FUT_K (2), USE_4BIT (1/0), P8_EVAL_BS (32).
"""
import os, re, sys, json, time, random, pickle, shutil, tarfile, subprocess, urllib.request, warnings
from datetime import datetime
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path

# ---- dependency bootstrap (Colab) ----
for pkg, imp in [('bitsandbytes', 'bitsandbytes'), ('peft', 'peft'),
                 ('accelerate', 'accelerate')]:
    try:
        __import__(imp)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          BitsAndBytesConfig, get_cosine_schedule_with_warmup)
from transformers.utils import logging as hf_logging
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import f1_score, accuracy_score

hf_logging.set_verbosity_error()
warnings.filterwarnings('ignore')

# ---------------- config ----------------
SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE, '|',
      torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', flush=True)
if DEVICE != 'cuda':
    raise SystemExit('Phase 8 requires a GPU (A100 recommended)')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

USE_4BIT = os.environ.get('USE_4BIT', '1') not in ('0', 'false', 'False')

OUT = Path(os.environ.get('P8_OUT', '/content/outputs'))
WIN = OUT / 'win_victory'
P8 = WIN / 'phase8'
P8.mkdir(parents=True, exist_ok=True)

MIRROR = Path(os.environ.get('P8_MIRROR', '/content/drive/MyDrive/p8_artifacts'))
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

def persist_tree(src_dir, arc_name):
    if not MIRROR_ON:
        return
    try:
        z = shutil.make_archive(str(OUT / arc_name), 'zip', root_dir=str(src_dir))
        persist(z)
    except Exception as e:
        log(f'  [mirror] adapter zip FAILED: {e}')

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

P8_DATASETS = [d.strip() for d in os.environ.get('P8_DATASETS', 'meld,iemocap').split(',') if d.strip()]
P8_MODEL = os.environ.get('P8_MODEL', 'Qwen/Qwen2.5-7B-Instruct')
P8_SPK = os.environ.get('P8_SPK', 'auto')
EPOCHS = int(os.environ.get('P8_EPOCHS', '4'))
PATIENCE = 2
BS = int(os.environ.get('P8_BS', '8'))
ACCUM = int(os.environ.get('P8_ACCUM', '4'))
EVAL_BS = int(os.environ.get('P8_EVAL_BS', '32'))
LR = float(os.environ.get('P8_LR', '1.5e-4'))
MAXLEN = int(os.environ.get('P8_MAXLEN', '1024'))
WARMUP_FRAC = 0.08
P8_RDROP = os.environ.get('P8_RDROP', '0') in ('1', 'true', 'True')   # arm 8b: R-Drop on answer tokens
P8_RDROP_ALPHA = float(os.environ.get('P8_RDROP_ALPHA', '1.0'))
P8_CW = os.environ.get('P8_CW', 'none')      # arm 8b: none|invsqrt|invfreq class-weighted CE
P8_PREFIX = os.environ.get('P8_PREFIX', '').strip('_')
LORA_R = int(os.environ.get('P8_LORA_R', '16'))
LORA_ALPHA = int(os.environ.get('P8_LORA_ALPHA', str(2 * LORA_R)))
assert P8_CW in ('none', 'invsqrt', 'invfreq')

def run_label():
    base = 'qwen25_7b'
    if P8_RDROP:
        base += '_rd'
    if P8_CW != 'none':
        base += '_cw'
    if LORA_R != 16:
        base += f'_r{LORA_R}'
    return f'{P8_PREFIX}_{base}' if P8_PREFIX else base

RUN = run_label()
PAST_K = int(os.environ.get('P8_PAST_K', '4'))   # exact parity with phase 6/7 encoders
FUT_K = int(os.environ.get('P8_FUT_K', '2'))
TURN_WORD_CAP = 60

IEM_LABEL_MAP = {
    'neutral': 'neutral', 'anger': 'angry', 'frustration': 'frustrated',
    'sadness': 'sad', 'happiness': 'happy', 'excited': 'excited',
}
# Neutral label-listing instructions only — pair-specific hints would be soft
# leakage (they encode error analysis of prior runs; encoders get no such hints).
SYS_MSGS = {
    'iemocap': ('Classify the emotion of the target utterance into exactly one '
                'of: happy, sad, neutral, angry, excited, frustrated. '
                'Output ONLY one exact label word.'),
    'meld': ('Classify the emotion of the target utterance into exactly one '
             'of: anger, disgust, fear, joy, neutral, sadness, surprise. '
             'Output ONLY one exact label word.'),
}
FOCUS_PAIRS = {
    'iemocap': [('happy', 'excited'), ('excited', 'happy'),
                ('frustrated', 'angry'), ('angry', 'frustrated')],
    'meld': [],
}
RARE = {'meld': ['fear', 'disgust'], 'iemocap': []}
REF_ROWS = {
    'meld': [
        dict(run='ref_phase1_baseline', acc=0.6391, wf1=0.6297, macroF1=0.4526),
        dict(run='ref_phase5_B_past_future', acc=0.6490, wf1=0.6414, macroF1=0.4675),
        dict(run='ref_phase6_ensemble', acc=0.6632, wf1=0.6589, macroF1=0.4990),
        dict(run='ref_InstructERC_llama2_7B', acc=None, wf1=0.6915, macroF1=None),
    ],
    'iemocap': [
        dict(run='ref_phase1_baseline', acc=0.5549, wf1=0.5515, macroF1=0.5371),
        dict(run='ref_InstructERC_llama2_7B', acc=None, wf1=0.7139, macroF1=None),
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
    url = os.environ.get('P8_IEMO_URL')
    if url:
        dest = Path('/content/iemocap_text_audio.tar.gz')
        log('downloading IEMOCAP tar from P8_IEMO_URL ...')
        urllib.request.urlretrieve(url, dest)
        if dest.exists() and dest.stat().st_size > 1e9:
            return dest
    link = os.environ.get('P8_IEMO_LINK')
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
    raise SystemExit('IEMOCAP tar not found — set P8_IEMO_URL or P8_IEMO_LINK '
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

def finish_structure(df):
    df = df.sort_values(['dlg_id', 'sort_key']).reset_index(drop=True)
    df['turn_idx'] = df.groupby('dlg_id').cumcount()
    return df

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
            rows.append(dict(utterance_id=uid, text=trans.get(uid, ''),
                             true_label=lab))
    df = pd.DataFrame(rows)
    cov = (df.text.str.len() > 0).mean()
    assert cov > 0.95, f'IEMOCAP transcript coverage {cov:.1%} < 95%'
    struct = iemocap_structure(df)
    df['dlg_id'] = df.utterance_id.map(lambda u: struct[u][0])
    df['sort_key'] = df.utterance_id.map(lambda u: struct[u][1])
    df['speaker_tag'] = df.utterance_id.map(lambda u: struct[u][2])
    df['session'] = df.utterance_id.str[:5]
    tr = finish_structure(df[df.session.isin(['Ses01', 'Ses02', 'Ses03'])])
    va = finish_structure(df[df.session == 'Ses04'])
    te = finish_structure(df[df.session == 'Ses05'])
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

# ---------------- prompt building ----------------
def spk_label(row, tgt_spk, spk_mode, smap=None):
    if smap is not None:
        return smap.get(row.speaker_tag, 'Speaker_?')
    if spk_mode == 'relative':
        return 'SELF' if row.speaker_tag == tgt_spk else 'OTHER'
    return str(row.speaker_tag)

def cap_words(text, cap=TURN_WORD_CAP):
    ws = str(text).split()
    return ' '.join(ws[:cap]) + (' …' if len(ws) > cap else '')

def dialogue_speaker_maps(ctx_df):
    """per-dialogue speaker_tag -> Speaker_N by first appearance (contamination
    control: replaces real character names that may exist in pretraining data)"""
    maps = {}
    for d, g in ctx_df.groupby('dlg_id', sort=False):
        seen = {}
        for t in sorted(g.itertuples(), key=lambda r: r.sort_key):
            if t.speaker_tag not in seen:
                seen[t.speaker_tag] = f'Speaker_{len(seen) + 1}'
        maps[d] = seen
    return maps

def build_prompts(df_target, ctx_df, classes, spk_mode, anon=False):
    """User prompt per row: [PAST]/[TARGET]/[FUTURE] sectioned transcript +
    question referencing the [TARGET] marker (robust to duplicate texts).
    anon=True replaces speaker names with per-dialogue Speaker_1/2/... ."""
    dlg_turns = {d: sorted(list(g.itertuples()), key=lambda r: r.sort_key)
                 for d, g in ctx_df.groupby('dlg_id', sort=False)}
    dlg_pos = {d: {r.utterance_id: i for i, r in enumerate(ts)}
               for d, ts in dlg_turns.items()}
    dlg_smaps = dialogue_speaker_maps(ctx_df) if anon else {}
    prompts = []
    for r in df_target.itertuples():
        ts = dlg_turns.get(r.dlg_id, [])
        i = dlg_pos.get(r.dlg_id, {}).get(r.utterance_id)
        smap = dlg_smaps.get(r.dlg_id) if anon else None
        if ts and i is not None:
            past = ts[max(0, i - PAST_K):i]
            fut = ts[i + 1:i + 1 + FUT_K]
            tgt = ts[i]
        else:
            past, fut, tgt = [], [], r
        tgt_lab = spk_label(tgt, r.speaker_tag, spk_mode, smap)
        lines = []
        if past:
            lines.append('[PAST]')
            for t in past:
                lines.append(f'{spk_label(t, r.speaker_tag, spk_mode, smap)}: {cap_words(t.text)}')
        lines.append('[TARGET]')
        lines.append(f'{tgt_lab}: {cap_words(tgt.text)}')
        if fut:
            lines.append('[FUTURE]')
            for t in fut:
                lines.append(f'{spk_label(t, r.speaker_tag, spk_mode, smap)}: {cap_words(t.text)}')
        transcript = '\n'.join(lines)
        if smap is not None:
            who = smap.get(r.speaker_tag, 'Speaker_?')
        elif spk_mode == 'relative':
            who = 'the speaker labeled SELF'
        else:
            who = str(r.speaker_tag)
        user = (
            f'Dialogue context:\n{transcript}\n\n'
            f'Question: What is the emotion of {who} in the [TARGET] utterance?\n'
            f'Answer:'
        )
        prompts.append(user)
    return prompts

def get_prompts(tag, splits, ctx_map, classes, spk_mode):
    ck = WIN / 'p8_cache' / f'{tag}_{spk_mode}_k{PAST_K}{FUT_K}_prompts.pkl'
    if ck.exists():
        return pickle.load(open(ck, 'rb'))
    out = {}
    for name in ['train', 'val', 'test']:
        out[name] = build_prompts(splits[name], ctx_map[name], classes, spk_mode)
        log(f'  [{tag}/{spk_mode}] built {name}: {len(out[name])} prompts')
    ck.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(ck, 'wb'))
    persist(ck)
    return out

# ---------------- tokenization / dataset ----------------
def encode_example(tok, user_prompt, sys_msg, answer=None):
    msgs = [{'role': 'system', 'content': sys_msg},
            {'role': 'user', 'content': user_prompt}]
    prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok.encode(prefix, add_special_tokens=False)
    if answer is None:
        if len(prompt_ids) > MAXLEN:
            prompt_ids = prompt_ids[-MAXLEN:]
        return prompt_ids
    ans_ids = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
    cap = MAXLEN - len(ans_ids)
    if len(prompt_ids) > cap:
        prompt_ids = prompt_ids[-cap:]
    ids = prompt_ids + ans_ids
    labels = [-100] * len(prompt_ids) + ans_ids
    return ids, labels

class SFTDataset(Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        return self.items[i]

def collate_sft(batch, pad_id):
    L = max(len(x[0]) for x in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    lab = torch.full((B, L), -100, dtype=torch.long)
    msk = torch.zeros((B, L), dtype=torch.long)
    cls = torch.zeros(B, dtype=torch.long)
    for i, (x, y, c) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        msk[i, :len(x)] = 1
        cls[i] = c
    return ids, msk, lab, cls

def answer_logits(model, ids, msk, lab):
    """forward, then select ONLY answer-token positions (N rows) in fp32.
    Boolean-mask indexing copies just those rows and its backward needs only
    indices, so the huge (B,L,V) logits tensor is freed immediately — this is
    what keeps R-Drop's double forward within memory budget."""
    out = model(input_ids=ids, attention_mask=msk)
    st = lab[:, 1:]
    m = st != -100
    sel = out.logits[:, :-1][m].float()
    y = st[m]
    del out
    return sel, y, m

def weighted_answer_ce(sel, y, m, cls_b, cw_vec):
    """CE over answer positions; when cw_vec is set, per-example class weights
    are expanded to positions in row-major order (matching boolean indexing)
    and normalized as a weighted mean so the loss scale matches unweighted."""
    ce = F.cross_entropy(sel, y, reduction='none')
    if cw_vec is None:
        return ce.mean()
    cnt = m.sum(1)
    wexp = torch.repeat_interleave(cw_vec[cls_b].to(sel.device), cnt)
    return (ce * wexp).sum() / wexp.sum().clamp(min=1e-6)

def collate_prompt(batch, pad_id):
    # LEFT padding: every row's real final token lands at position L-1.
    # RoPE relative positions are shift-invariant, so left padding is exact.
    L = max(len(x) for x in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    msk = torch.zeros((B, L), dtype=torch.long)
    for i, x in enumerate(batch):
        ids[i, L - len(x):] = torch.tensor(x)
        msk[i, L - len(x):] = 1
    return ids, msk

# ---------------- model ----------------
def load_base():
    kw = dict(device_map='cuda', torch_dtype=torch.bfloat16)
    try:
        import flash_attn  # noqa
        kw['attn_implementation'] = 'flash_attention_2'
    except Exception:
        kw['attn_implementation'] = 'sdpa'
    if USE_4BIT:
        kw['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(P8_MODEL, **kw), kw.get('attn_implementation')

def build_model():
    base, attn = load_base()
    log(f'  attention: {attn} | mode: {"QLoRA-NF4" if USE_4BIT else "BF16-LoRA"}')
    if USE_4BIT:
        base = prepare_model_for_kbit_training(base)
    lconf = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
                       bias='none', task_type='CAUSAL_LM',
                       target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                                       'gate_proj', 'up_proj', 'down_proj'])
    model = get_peft_model(base, lconf)
    model.print_trainable_parameters()
    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
    except TypeError:
        model.gradient_checkpointing_enable()
    if not USE_4BIT:
        try:
            model.enable_input_require_grads()
        except Exception:
            pass
    return model

def label_first_ids(tok, classes):
    firsts, full = [], {}
    for c in classes:
        ids = tok.encode(c, add_special_tokens=False)
        firsts.append(ids[0])
        full[c] = (ids[0], tok.decode([ids[0]]), len(ids))
    if len(set(firsts)) != len(firsts):
        raise SystemExit(f'label first tokens not distinct: {full}')
    return firsts, full

# ---------------- inference ----------------
@torch.no_grad()
def predict_df(model, tok, prompt_ids_list, df, classes, first_ids):
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    loader = DataLoader(prompt_ids_list, batch_size=EVAL_BS, shuffle=False,
                        num_workers=2, collate_fn=lambda b: collate_prompt(b, pad_id))
    model.eval()
    cand = torch.tensor(first_ids, device=DEVICE)
    logits_all, probs_all = [], []
    for ids, msk in loader:
        ids, msk = ids.to(DEVICE), msk.to(DEVICE)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True):
            out = model(input_ids=ids, attention_mask=msk)
        lg = out.logits[:, -1].float()                     # left-padded: last pos
        cls_lg = lg.index_select(1, cand)                  # (B, ncls)
        logits_all.append(cls_lg.cpu())
        probs_all.append(F.softmax(cls_lg, -1).cpu())
    logits = torch.cat(logits_all).numpy()
    probs = torch.cat(probs_all).numpy()
    pred_idx = probs.argmax(1)
    srt = np.sort(probs, axis=1)
    margin = srt[:, -1] - srt[:, -2] if probs.shape[1] > 1 else srt[:, -1]
    out_df = df[['utterance_id', 'true_label']].copy().reset_index(drop=True)
    out_df['pred_idx'] = pred_idx
    out_df['pred_label'] = [classes[i] for i in pred_idx]
    out_df['margin'] = margin
    for ci, c in enumerate(classes):
        out_df[f'prob_{c}'] = probs[:, ci]
        out_df[f'logit_{c}'] = logits[:, ci]
    return out_df

# ---------------- training ----------------
def run_qlora(tag, tr, va, te, prompts, classes, first_ids, ctx_map, spk_mode):
    (P8 / tag).mkdir(parents=True, exist_ok=True)   # preds/summary target
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    tok = AutoTokenizer.from_pretrained(P8_MODEL)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sys_msg = SYS_MSGS.get(tag, SYS_MSGS['meld'])
    model = build_model()

    ytr = tr.true_label.values
    train_items = []
    for i, up in enumerate(prompts['train']):
        xi, yi = encode_example(tok, up, sys_msg, ytr[i])
        train_items.append((xi, yi, int(classes.index(ytr[i]))))

    cw_vec = None
    if P8_CW != 'none':
        cnt = np.array([np.sum(ytr == c) for c in classes], dtype=np.float64)
        w = 1.0 / np.sqrt(cnt) if P8_CW == 'invsqrt' else 1.0 / cnt
        w = w / w.mean()
        cw_vec = torch.tensor(w, dtype=torch.float32, device=DEVICE)
        log(f'  [{tag}] class weights ({P8_CW}): ' +
            ', '.join(f'{c}={wi:.2f}' for c, wi in zip(classes, w)))
    enc_cache = {}
    for sn in ['val', 'test']:
        enc_cache[sn] = [encode_example(tok, up, sys_msg) for up in prompts[sn]]

    pad_id = tok.pad_token_id
    ds_tr = SFTDataset(train_items)
    loader = DataLoader(ds_tr, batch_size=BS, shuffle=True, num_workers=2,
                        collate_fn=lambda b: collate_sft(b, pad_id), drop_last=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt_name = 'paged_adamw_8bit' if USE_4BIT else 'adamw_torch_fused'
    try:
        import bitsandbytes as bnb
        opt = (bnb.optim.PagedAdamW8bit(trainable, lr=LR, weight_decay=0.01)
               if USE_4BIT else torch.optim.AdamW(trainable, lr=LR,
                                                  weight_decay=0.01, fused=True))
    except Exception as e:
        log(f'  optimizer fallback to AdamW ({e})')
        opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
    log(f'  optimizer: {opt_name}')
    opt_steps = max(len(loader) // ACCUM, 1)
    total_steps = EPOCHS * opt_steps
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP_FRAC * total_steps),
                                            total_steps)

    l2i = {c: i for i, c in enumerate(classes)}
    yva = va.true_label.map(l2i).values
    best_wf1, bad = -1.0, 0
    best_dir = P8 / tag / 'adapter_best'
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1, EPOCHS + 1):
        model.train(); tot, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (ids, msk, lab, cls_b) in enumerate(loader):
            ids, msk, lab = ids.to(DEVICE), msk.to(DEVICE), lab.to(DEVICE)
            cls_b = cls_b.to(DEVICE)
            if P8_RDROP or cw_vec is not None:
                lg1, y1, m1 = answer_logits(model, ids, msk, lab)
                ce1 = weighted_answer_ce(lg1, y1, m1, cls_b, cw_vec)
                if P8_RDROP:
                    lg2, _, m2 = answer_logits(model, ids, msk, lab)
                    ce2 = weighted_answer_ce(lg2, y1, m2, cls_b, cw_vec)
                    p1 = F.softmax(lg1, -1); p2 = F.softmax(lg2, -1)
                    kl = 0.5 * (F.kl_div(p1.log(), p2, reduction='batchmean') +
                                F.kl_div(p2.log(), p1, reduction='batchmean'))
                    loss = 0.5 * (ce1 + ce2) + P8_RDROP_ALPHA * kl
                else:
                    loss = ce1
            else:
                loss = model(input_ids=ids, attention_mask=msk, labels=lab).loss
            loss = loss / ACCUM
            loss.backward()
            if (step + 1) % ACCUM == 0 or (step + 1) == len(loader):
                nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sched.step()
                opt.zero_grad(set_to_none=True)
            tot += loss.item() * ACCUM; nb += 1
            if step % 200 == 0:
                print(f'    [{tag}] ep{ep} step {step}/{len(loader)} '
                      f'loss={tot/max(nb,1):.4f} lr={sched.get_last_lr()[0]:.2e}',
                      flush=True)
        torch.cuda.empty_cache()   # defrag before large-batch validation inference
        pv = predict_df(model, tok, enc_cache['val'], va, classes, first_ids)
        vw = f1_score(yva, pv.pred_idx.values, average='weighted')
        print(f'  [{tag}] ep{ep}/{EPOCHS} loss={tot/max(nb,1):.4f} '
              f'val_wF1={vw:.4f} ({(time.time()-t0)/60:.1f}min)', flush=True)
        if vw > best_wf1:
            best_wf1, bad = vw, 0
            if best_dir.exists():
                shutil.rmtree(best_dir)
            model.save_pretrained(best_dir)
            log(f'  [{tag}] saved best adapter (val_wF1={best_wf1:.4f})')
        else:
            bad += 1
            if bad >= PATIENCE:
                log(f'  [{tag}] early stop ep{ep}')
                break
    train_sec = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 2**30

    # reload best adapter into a fresh base (drop all training refs first)
    from peft import PeftModel
    del opt, sched, loader, ds_tr, train_items, trainable, model
    torch.cuda.empty_cache()
    base, _ = load_base()
    model = PeftModel.from_pretrained(base, str(best_dir))
    model.eval()

    pv_val = predict_df(model, tok, enc_cache['val'], va, classes, first_ids)
    pv_te = predict_df(model, tok, enc_cache['test'], te, classes, first_ids)

    # MELD contamination control: same trained adapter, but character names
    # replaced per dialogue by Speaker_1/2/... (Qwen pretraining plausibly
    # contains Friends scripts — measures reliance on memorized content)
    if tag == 'meld':
        anon_prompts = build_prompts(te, ctx_map['test'], classes, spk_mode,
                                     anon=True)
        enc_anon = [encode_example(tok, up, sys_msg) for up in anon_prompts]
        pv_anon = predict_df(model, tok, enc_anon, te, classes, first_ids)
        f = P8 / tag / f'preds_{RUN}_test_anon.csv'
        pv_anon.to_csv(f, index=False); persist(f)
        yte_tmp = te.true_label.map(l2i).values
        w_named = f1_score(yte_tmp, pv_te.pred_idx.values, average='weighted')
        w_anon = f1_score(yte_tmp, pv_anon.pred_idx.values, average='weighted')
        log(f'  [meld] CONTAMINATION CONTROL: test wF1 named={w_named:.4f} '
            f'vs anonymized={w_anon:.4f} (delta={w_named - w_anon:+.4f}) — '
            f'{"WARNING: large drop suggests name/memorization reliance"
              if w_named - w_anon > 0.01 else "small delta: not name-dependent"}')

    persist_tree(best_dir, f'win_victory/phase8/{tag}/adapter_{RUN}_{tag}')
    yte = te.true_label.map(l2i).values
    met = dict(acc=accuracy_score(yte, pv_te.pred_idx.values),
               wf1=f1_score(yte, pv_te.pred_idx.values, average='weighted'),
               macroF1=f1_score(yte, pv_te.pred_idx.values, average='macro'),
               val_wf1=best_wf1, train_min=round(train_sec / 60, 1),
               peak_gb=round(peak_gb, 2))
    for sn, pvx in [('val', pv_val), ('test', pv_te)]:
        f = P8 / tag / f'preds_{RUN}_{sn}.csv'
        pvx.to_csv(f, index=False); persist(f)
    log(f'  [{tag}/{RUN}] TEST acc={met["acc"]:.4f} wF1={met["wf1"]:.4f} '
        f'macroF1={met["macroF1"]:.4f} | val_wF1={best_wf1:.4f} '
        f'({train_sec/60:.1f}min peak={peak_gb:.1f}GB)', flush=True)
    del model, base
    torch.cuda.empty_cache()
    return met

# ---------------- cross-architecture ensemble ----------------
def _fit_temperature(logits, y):
    """grid-search temperature minimizing NLL"""
    best_t, best_nll = 1.0, 1e18
    for t in np.arange(0.5, 3.01, 0.25):
        z = logits / t
        z = z - z.max(1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
        if nll < best_nll:
            best_nll, best_t = nll, t
    return best_t

def _logits_of(pv, classes):
    if f'logit_{classes[0]}' in pv.columns:
        return pv[[f'logit_{c}' for c in classes]].values
    return np.log(np.clip(pv[[f'prob_{c}' for c in classes]].values, 1e-9, 1))

def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def _wf1(y, p):
    return f1_score(y, p, average='weighted')

def find_encoder_preds(tag, classes):
    """scan local + Drive mirror for phase7 preds_{run}_{split}.csv files"""
    roots = [OUT / 'win_victory' / 'phase7' / tag,
             Path(f'/content/drive/MyDrive/p7_artifacts/win_victory/phase7/{tag}')]
    found = {}
    for root in roots:
        if not root.exists():
            continue
        for f in sorted(root.glob('preds_*_val.csv')):
            run = f.name[len('preds_'):-len('_val.csv')]
            ft = root / f'preds_{run}_test.csv'
            if ft.exists() and run not in found:
                try:
                    found[run] = (pd.read_csv(f), pd.read_csv(ft))
                except Exception:
                    pass
    return found

def _aligned_logits(pv, classes, ref_ids):
    """logits matrix reindexed to the reference utterance order"""
    if f'logit_{classes[0]}' in pv.columns:
        cols = [f'logit_{c}' for c in classes]
    else:
        cols = [f'prob_{c}' for c in classes]
    sub = pv.set_index('utterance_id').reindex(ref_ids)
    if sub[cols[0]].isna().any():
        return None
    m = sub[cols].values
    if cols[0].startswith('prob_'):
        m = np.log(np.clip(m, 1e-9, 1))
    return m

def ensemble_with_encoders(tag, pv_q_val, pv_q_test, va, te, classes, l2i):
    """temperature-scale each model on val, grid-search pair weights, report."""
    enc = find_encoder_preds(tag, classes)
    if not enc:
        log(f'  [{tag}] no encoder preds found — skipping cross-arch ensemble')
        return []
    yva = va.true_label.map(l2i).values
    yte = te.true_label.map(l2i).values
    va_ids = va.utterance_id.values
    te_ids = te.utterance_id.values
    rows = []

    models = {RUN: (pv_q_val, pv_q_test)}
    models.update(enc)
    # temperature-scale each on val; ALL matrices aligned to split utterance order
    scaled = {}
    for name, (pv_v, pv_t) in models.items():
        lv = _aligned_logits(pv_v, classes, va_ids)
        lt = _aligned_logits(pv_t, classes, te_ids)
        if lv is None or lt is None or len(lv) != len(yva) or len(lt) != len(yte):
            log(f'  [{tag}] {name}: preds missing utterances — skipped in ensemble')
            continue
        T = _fit_temperature(lv, yva)
        scaled[name] = (_softmax(lv / T), _softmax(lt / T), T)
        log(f'  [{tag}] {name}: temperature T={T:.2f}')
    names = list(scaled)
    if RUN not in names:
        return []
    for other in names:
        if other == RUN:
            continue
        best_w, best_vw = 0.5, -1
        for w in np.arange(0.0, 1.01, 0.05):
            mix = w * scaled[RUN][0] + (1 - w) * scaled[other][0]
            vw = _wf1(yva, mix.argmax(1))
            if vw > best_vw:
                best_vw, best_w = vw, w
        mix_te = best_w * scaled[RUN][1] + (1 - best_w) * scaled[other][1]
        pred = mix_te.argmax(1)
        rows.append(dict(run=f'ens_qwen+{other}@{best_w:.2f}', variant='xarch_ensemble',
                         val_wf1=best_vw, acc=accuracy_score(yte, pred),
                         wf1=_wf1(yte, pred),
                         macroF1=f1_score(yte, pred, average='macro')))
        log(f'  [{tag}] qwen+{other}@{best_w:.2f}: val_wF1={best_vw:.4f} '
            f'test_wF1={rows[-1]["wf1"]:.4f}')
    return rows

# ---------------- diagnostics ----------------
def diagnostics(tag, pv_q, pv_enc, te, classes, l2i):
    y = te.true_label.values
    qp = pv_q.pred_label.values
    print(f'\n[{tag}] error diagnostics ({RUN}, n={len(te)}):')
    for a, b in FOCUS_PAIRS.get(tag, []):
        n = ((y == a) & (qp == b)).sum()
        tot = (y == a).sum()
        print(f'  {a} -> {b}: {n}/{tot} ({n/max(tot,1):.1%})')
    for rc in RARE.get(tag, []):
        tot = (y == rc).sum()
        hit = ((y == rc) & (qp == rc)).sum()
        print(f'  {rc} recall: {hit}/{tot} ({hit/max(tot,1):.1%})')
    if tag == 'meld':
        neu_err = ((y != 'neutral') & (qp == 'neutral')).sum()
        nonneu = (y != 'neutral').sum()
        print(f'  non-neutral -> neutral: {neu_err}/{nonneu} ({neu_err/max(nonneu,1):.1%})')
    if pv_enc is not None:
        ep = pv_enc.pred_label.values
        q_right = qp == y; e_right = ep == y
        both = (q_right & e_right).sum()
        q_only = (q_right & ~e_right).sum()
        e_only = (~q_right & e_right).sum()
        neither = (~q_right & ~e_right).sum()
        print(f'  vs {getattr(pv_enc, "name", "encoder")}: both={both} '
              f'qwen-only={q_only} enc-only={e_only} neither={neither}')

# ---------------- main ----------------
def main():
    log('=' * 72)
    log('PHASE 8 — 7B causal LLM ERC (classification-by-verbalizer)')
    log(f'datasets={P8_DATASETS} model={P8_MODEL} spk={P8_SPK} '
        f'bs={BS}x{ACCUM} lr={LR} epochs={EPOCHS} past_k={PAST_K} fut_k={FUT_K} '
        f'mode={"QLoRA-NF4" if USE_4BIT else "BF16-LoRA"} run={RUN} '
        f'rdrop={P8_RDROP}(a={P8_RDROP_ALPHA}) cw={P8_CW} lora=r{LORA_R}/a{LORA_ALPHA}')
    log('=' * 72)

    summary = []
    tok = AutoTokenizer.from_pretrained(P8_MODEL)

    for ds in P8_DATASETS:
        if ds == 'iemocap':
            try:
                tr, va, te, ctx_map = load_iemocap()
            except SystemExit as e:
                log(f'[iemocap] SKIPPED: {e}')
                continue
            spk_mode = 'relative' if P8_SPK == 'auto' else P8_SPK
        elif ds == 'meld':
            tr, va, te, ctx_map = load_meld()
            spk_mode = 'names' if P8_SPK == 'auto' else P8_SPK
        else:
            log(f'unknown dataset {ds}, skipping'); continue
        classes = sorted(tr.true_label.unique())
        l2i = {c: i for i, c in enumerate(classes)}
        log(f'[{ds}] classes={classes} spk_mode={spk_mode}')
        splits = {'train': tr, 'val': va, 'test': te}
        tag = ds

        first_ids, full_map = label_first_ids(tok, classes)
        log(f'[{ds}] label first-token map: '
            f'{ {c: full_map[c] for c in classes} }')

        preds_exist = all((P8 / tag / f'preds_{RUN}_{s}.csv').exists()
                          for s in ['val', 'test'])
        if preds_exist:
            log(f'[{tag}/{RUN}] artifacts found — skipping training')
            pv_q_val = pd.read_csv(P8 / tag / f'preds_{RUN}_val.csv')
            pv_q_test = pd.read_csv(P8 / tag / f'preds_{RUN}_test.csv')
            yte = te.true_label.map(l2i).values
            met = dict(acc=accuracy_score(yte, pv_q_test.pred_idx.values),
                       wf1=_wf1(yte, pv_q_test.pred_idx.values),
                       macroF1=f1_score(yte, pv_q_test.pred_idx.values,
                                        average='macro'))
            summary.append(dict(dataset=tag, run=RUN, **met))
        else:
            prompts = get_prompts(tag, splits, ctx_map, classes, spk_mode)
            log(f'[{tag}] sample prompt:\n{"-"*50}\n{prompts["train"][0]}\n{"-"*50}')
            met = run_qlora(tag, tr, va, te, prompts, classes, first_ids,
                            ctx_map, spk_mode)
            summary.append(dict(dataset=tag, run=RUN, **met))
            pv_q_val = pd.read_csv(P8 / tag / f'preds_{RUN}_val.csv')
            pv_q_test = pd.read_csv(P8 / tag / f'preds_{RUN}_test.csv')

        # cross-architecture ensemble + diagnostics
        ens_rows = ensemble_with_encoders(tag, pv_q_val, pv_q_test, va, te,
                                          classes, l2i)
        for r in ens_rows:
            summary.append(dict(dataset=tag, **r))
        enc = find_encoder_preds(tag, classes)
        pv_enc = None
        if enc:
            # select diagnostic comparison encoder by VAL wF1 (never test)
            yva_d = va.true_label.map(l2i).values
            best_enc, best_vw_d = None, -1
            for rn, (pv_v, pv_t) in enc.items():
                if len(pv_v) == len(va) and len(pv_t) == len(te):
                    vw = _wf1(yva_d, pv_v.pred_idx.values)
                    if vw > best_vw_d:
                        best_vw_d, best_enc = vw, rn
            if best_enc is not None:
                pv_enc = enc[best_enc][1].copy()
                pv_enc.name = best_enc
        diagnostics(tag, pv_q_test, pv_enc, te, classes, l2i)

        print('\n' + '=' * 90)
        print(f'PHASE 8 SUMMARY — {tag.upper()} (test n={len(te)})')
        print('=' * 90)
        print(f'{"run":48s} {"acc":>7s} {"wF1":>7s} {"macroF1":>8s}')
        print('-' * 74)
        for r in REF_ROWS.get(tag, []):
            acc = f'{r["acc"]:7.4f}' if r['acc'] is not None else '   -   '
            mf = f'{r["macroF1"]:8.4f}' if r['macroF1'] is not None else '   -    '
            print(f'{r["run"]:48s} {acc} {r["wf1"]:7.4f} {mf}')
        for r in summary:
            if r.get('dataset') == tag and 'wf1' in r:
                print(f'{r["run"]:48s} {r.get("acc", float("nan")):7.4f} '
                      f'{r.get("wf1", float("nan")):7.4f} '
                      f'{r.get("macroF1", float("nan")):8.4f}')
        sdf = pd.DataFrame([r for r in summary if r.get('dataset') == tag])
        sdf.to_csv(P8 / tag / 'phase8_summary.csv', index=False)
        persist(P8 / tag / 'phase8_summary.csv')

    log('DONE.')

if __name__ == '__main__':
    main()
