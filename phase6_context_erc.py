#!/usr/bin/env python3
"""
Phase 6 — Context ERC v2: multi-layer WLP + relative-speaker delta pooling
+ R-Drop + backbone scaling + post-hoc logit adjustment.

Currently implements MELD only (official train/dev/test splits are already
dialogue-disjoint — no val-leak fix needed). IEMOCAP path is intentionally
omitted until its transcript tar is available on the new Drive.

Runs (env P6_RUNS, default '1,2,3,4'):
  1: roberta-base + past_future ctx + [CLS]+target-span pool, CE
  2: + multi-layer WLP (every-3rd hidden-state layer mix) + delta pooling
     [h_t, h_t-h_self, h_t-h_other] -> Linear(3D,256)
  3: Run 2 + R-Drop consistency regularization (alpha=1.0)
  4: best architecture of runs 1-3 on roberta-large (T4-safe:
     grad-checkpointing, fp16, bs=4 x accum=8, lr_enc=1e-5, LLRD=0.95)

Post-hoc (always runs on completed runs): backbone-probability ensemble
(val-tuned) + temperature scaling + logit-prior adjustment (val-tuned).

Speaker tags: P6_SPK='names' (MELD character names, default) or
'relative' -> [SELF]/[OTHER] relative to each target's speaker.

Env: P6_DATASETS (only 'meld'), P6_RUNS, P6_SPK, P6_OUT, P6_MIRROR.
Drive mirror auto-OFF when Drive is not mounted -> safe on a fresh Colab
instance / different Google account. All inputs are public (GitHub MELD
CSVs, HF weights, pip). No prior artifacts required.
"""
import os, sys, json, time, random, pickle, shutil, urllib.request, warnings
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
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

hf_logging.set_verbosity_error()
warnings.filterwarnings('ignore')

# ---------------- config ----------------
SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE, '|',
      torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', flush=True)

OUT = Path(os.environ.get('P6_OUT', '/content/outputs'))
WIN = OUT / 'win_victory'
P6 = WIN / 'phase6'
(P6 / 'meld').mkdir(parents=True, exist_ok=True)

MIRROR = Path(os.environ.get('P6_MIRROR', '/content/drive/MyDrive/p6_artifacts'))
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

P6_DATASETS = [d.strip() for d in os.environ.get('P6_DATASETS', 'meld').split(',') if d.strip()]
P6_RUNS = set(os.environ.get('P6_RUNS', '1,2,3,4').split(','))
P6_SPK = os.environ.get('P6_SPK', 'names')          # 'names' | 'relative'
assert P6_SPK in ('names', 'relative')

MAX_LEN = 384
PAST_K, FUT_K = 4, 2                                # past_future window
FT_EPOCHS, FT_PATIENCE = 6, 2
EVAL_BS = 32
RDROP_ALPHA = 1.0
WD, WARMUP_FRAC = 0.01, 0.10
LARGE_MODEL = 'roberta-large'
LLRD_DECAY = 0.95

# Phase-1 / Phase-5 reference rows (MELD, test n=2610) — static, for deltas
REF_ROWS = [
    dict(run='ref_phase1_baseline', acc=0.6391, wf1=0.6297, macroF1=0.4526, val_wf1=0.6100),
    dict(run='ref_phase5_B_past_future', acc=0.6490, wf1=0.6414, macroF1=0.4675, val_wf1=0.6219),
]

# ---------------- data (MELD, public GitHub) ----------------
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

# ---------------- context sample assembly (v2: 3 masks + speaker mode) ----------------
def _role_of(turn_spk, tgt_spk):
    return 'self' if turn_spk == tgt_spk else 'other'

def build_samples_for_split(df_target, ctx_df, tok, spk_mode):
    """Tokenize past_future windows. ctx_df = the split's own dialogue pool
    (MELD splits are dialogue-disjoint, so each split sees its full dialogues).
    Returns per-sample (ids, tmask, smask, omask)."""
    # per-turn token ids; key depends on speaker mode
    # names: (uid, None) ; relative: (uid, 'self'|'other'|'target')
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
    # dialogue -> ordered turn rows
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
            past = ts[max(0, i - 50):i]      # generous pool; window trims below
            fut = ts[i + 1:i + 1 + 50]
            tgt = ts[i]
        out.append(assemble_v2(r, tgt, past, fut, turn_ids, tok, spk_mode))
    return out

def assemble_v2(r, tgt_row, past_rows, fut_rows, turn_ids, tok, spk_mode):
    """Build token ids + 3 role masks for one target utterance.
    Truncation: target never truncated (unless alone > budget); context
    dropped oldest-past first, then farthest-future."""
    bos, sep, eos = tok.bos_token_id, tok.sep_token_id, tok.eos_token_id
    BUD = MAX_LEN - 2
    if tgt_row is not None:
        tids = turn_ids(tgt_row, 'target')[:BUD]
    else:
        tids = turn_ids(r, 'target')[:BUD]
    tgt_seg = tok('[TARGET]', add_special_tokens=False)['input_ids'] + tids

    # candidate context pieces: (ids, is_self) in chronological order
    pcand = []
    for t in past_rows[-(PAST_K + 6):]:        # look back a bit extra, trim by budget
        role = _role_of(t.speaker_tag, r.speaker_tag)
        pcand.append((turn_ids(t, role), role == 'self'))
    fcand = []
    for t in fut_rows[:(FUT_K + 6)]:
        role = _role_of(t.speaker_tag, r.speaker_tag)
        fcand.append((turn_ids(t, role), role == 'self'))

    pa = tok('[PAST]', add_special_tokens=False)['input_ids']
    fa = tok('[FUTURE]', add_special_tokens=False)['input_ids']
    # budget: target seg + sep + section markers (conservative: always count)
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

def get_samples(tag, tok, splits, suffix):
    """Cached tokenized samples; independent of model arch (same ids/masks)."""
    ck = WIN / 'p6_cache' / f'{tag}_{P6_SPK}_{suffix}.pkl'
    if ck.exists():
        return pickle.load(open(ck, 'rb'))
    out = {}
    for name in ['train', 'val', 'test']:
        rows = build_samples_for_split(splits[name], splits[name], tok, P6_SPK)
        out[name] = rows
        ids = [r[0] for r in rows]
        log(f'  [{tag}/{P6_SPK}] tokenized {name}: {len(ids)} seqs')
    ck.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(ck, 'wb'))
    persist(ck)
    return out

class P6Dataset(Dataset):
    def __init__(self, rows, y=None):
        self.rows, self.y = rows, y
        self.n = len(rows)
    def __len__(self): return self.n
    def __getitem__(self, i):
        ids, tm, sm, om = self.rows[i]
        b = dict(ids=ids, tmask=tm, smask=sm, omask=om)
        if self.y is not None:
            b['label'] = int(self.y[i])
        return b

def collate_p6(batch, pad_id):
    L = max(len(b['ids']) for b in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    msk = torch.zeros((B, L), dtype=torch.long)
    tm = torch.zeros((B, L), dtype=torch.float)
    sm = torch.zeros((B, L), dtype=torch.float)
    om = torch.zeros((B, L), dtype=torch.float)
    for i, b in enumerate(batch):
        l = len(b['ids'])
        ids[i, :l] = torch.tensor(b['ids'])
        msk[i, :l] = 1
        tm[i, :l] = torch.tensor(b['tmask'], dtype=torch.float)
        sm[i, :l] = torch.tensor(b['smask'], dtype=torch.float)
        om[i, :l] = torch.tensor(b['omask'], dtype=torch.float)
    out = (ids, msk, tm, sm, om)
    if 'label' in batch[0]:
        out += (torch.tensor([b['label'] for b in batch], dtype=torch.long),)
    return out

# ---------------- model ----------------
def mean_pool(h, m):
    m = m.unsqueeze(-1)
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)

class P6Model(nn.Module):
    """arch='cls_tgt': last_hidden_state -> [CLS, target-mean] -> 2D head.
    arch='wlp_delta': every-3rd-layer softmax mix -> token H ->
    [h_t, h_t-h_self, h_t-h_other] -> 3D head."""
    def __init__(self, model_name, ncls, arch):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(
                model_name, attn_implementation='sdpa')
        except Exception:
            self.encoder = AutoModel.from_pretrained(model_name)
        self.arch = arch
        D = self.encoder.config.hidden_size
        self.sel = None
        if arch == 'wlp_delta':
            L = self.encoder.config.num_hidden_layers
            self.sel = list(range(3, L + 1, 3))
            self.mix_ln = nn.LayerNorm(D)
            self.w = nn.Parameter(torch.zeros(len(self.sel)))
            self.gamma = nn.Parameter(torch.ones(1))
            in_dim = 3 * D
        else:
            in_dim = 2 * D
        self.head = nn.Sequential(
            nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(256, ncls))

    def encode(self, ids, mask):
        if self.arch == 'wlp_delta':
            hs = self.encoder(input_ids=ids, attention_mask=mask,
                              output_hidden_states=True).hidden_states
            a = torch.softmax(self.w, 0)
            H = self.gamma * sum(
                a[k] * self.mix_ln(hs[ly].float())
                for k, ly in enumerate(self.sel))
            return H
        return self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state

    def forward(self, ids, mask, tmask, smask, omask):
        H = self.encode(ids, mask)
        if self.arch == 'wlp_delta':
            h_t = mean_pool(H, tmask)
            h_s = mean_pool(H, smask)
            h_o = mean_pool(H, omask)
            has_s = (smask.sum(1) > 0).float().unsqueeze(-1)
            has_o = (omask.sum(1) > 0).float().unsqueeze(-1)
            z = torch.cat([h_t, (h_t - h_s) * has_s, (h_t - h_o) * has_o], -1)
        else:
            z = torch.cat([H[:, 0], mean_pool(H, tmask)], -1)
        return self.head(z)

# ---------------- optimizer helpers ----------------
def find_layer_list(model, max_depth=5):
    """Locate the transformer-layer ModuleList robust to transformers v4/v5."""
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

def build_optimizer(model, lr_enc, lr_head, llrd):
    enc = model.encoder
    hp = list(model.head.parameters())
    if model.arch == 'wlp_delta':
        hp += list(model.mix_ln.parameters()) + [model.w, model.gamma]
    if llrd:
        _, _, layers = find_layer_list(enc)
        L = len(layers)
        groups = []
        emb = getattr(enc, 'embeddings', None)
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
    groups.append({'params': hp, 'lr': lr_head})
    return torch.optim.AdamW(groups, weight_decay=WD)

# ---------------- training ----------------
def run_finetune(tag, run_name, arch, rdrop, model_name, lr_enc, bs, accum,
                 tr, va, te, samples, classes, l2i):
    ncls = len(classes)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if DEVICE == 'cuda':
        torch.cuda.manual_seed_all(SEED)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = P6Model(model_name, ncls, arch).to(DEVICE)
    llrd = 'large' in model_name
    if DEVICE == 'cuda':
        enc = model.encoder
        gc = getattr(enc, 'gradient_checkpointing_enable', None) or \
             getattr(enc, 'set_gradient_checkpointing', None)
        if gc is not None and 'large' in model_name:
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
            print(f'  [{tag}/{run_name}] grad checkpointing ON', flush=True)

    pad_id = tok.pad_token_id
    ytr = tr.true_label.map(l2i).values
    ds_tr = P6Dataset(samples['train'], ytr)
    loader = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=2,
                        collate_fn=lambda b: collate_p6(b, pad_id),
                        drop_last=False)
    opt = build_optimizer(model, lr_enc, 1e-4, llrd)
    opt_steps = (len(loader) + accum - 1) // accum
    total_steps = FT_EPOCHS * opt_steps
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP_FRAC * total_steps),
                                            total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE == 'cuda'))
    ce = nn.CrossEntropyLoss()
    amp_dtype = torch.float16

    yva = va.true_label.map(l2i).values
    best_wf1, best_state, bad = -1.0, None, 0
    t0 = time.time()
    if DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, FT_EPOCHS + 1):
        model.train(); tot, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (ids, msk, tm, sm, om, yb) in enumerate(loader):
            ids, msk = ids.to(DEVICE), msk.to(DEVICE)
            tm, sm, om, yb = tm.to(DEVICE), sm.to(DEVICE), om.to(DEVICE), yb.to(DEVICE)
            with torch.autocast('cuda', dtype=amp_dtype,
                                enabled=(DEVICE == 'cuda')):
                l1 = model(ids, msk, tm, sm, om)
                if rdrop:
                    l2 = model(ids, msk, tm, sm, om)
                    loss = 0.5 * (ce(l1, yb) + ce(l2, yb))
                    p1 = F.softmax(l1.float(), -1); p2 = F.softmax(l2.float(), -1)
                    kl = 0.5 * (F.kl_div(p1.log(), p2, reduction='batchmean') +
                                F.kl_div(p2.log(), p1, reduction='batchmean'))
                    loss = loss + RDROP_ALPHA * kl
                else:
                    loss = ce(l1, yb)
                loss = loss / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            tot += loss.item() * accum; nb += 1
        pv = predict_df(model, samples['val'], va, classes, l2i, EVAL_BS, tok)
        vw = f1_score(yva, pv.pred_idx.values, average='weighted')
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

    if model.arch == 'wlp_delta':
        w = torch.softmax(model.w.detach().float().cpu(), 0).numpy()
        print(f'  [{tag}/{run_name}] WLP layer weights: '
              + ', '.join(f'L{ly}={wi:.3f}' for ly, wi in zip(model.sel, w)),
              flush=True)
        log(f'  [{tag}/{run_name}] WLP weights: '
            + json.dumps({str(ly): round(float(wi), 4)
                          for ly, wi in zip(model.sel, w)}))

    pv_val = predict_df(model, samples['val'], va, classes, l2i, EVAL_BS, tok)
    pv_te = predict_df(model, samples['test'], te, classes, l2i, EVAL_BS, tok)
    ckpt = P6 / tag / f'ckpt_{run_name}.pt'
    torch.save({'arch': arch, 'model': model_name,
                'state': {k: v.cpu() for k, v in model.state_dict().items()},
                'classes': classes}, ckpt)
    persist(ckpt)
    yte = te.true_label.map(l2i).values
    met = dict(acc=accuracy_score(yte, pv_te.pred_idx.values),
               wf1=f1_score(yte, pv_te.pred_idx.values, average='weighted'),
               macroF1=f1_score(yte, pv_te.pred_idx.values, average='macro'),
               val_wf1=best_wf1, train_min=round(train_sec / 60, 1),
               peak_gb=round(peak_gb, 2))
    for split_name, pv in [('val', pv_val), ('test', pv_te)]:
        f = P6 / tag / f'preds_{run_name}_{split_name}.csv'
        pv.to_csv(f, index=False); persist(f)
    log(f'  [{tag}/{run_name}] TEST acc={met["acc"]:.4f} wF1={met["wf1"]:.4f} '
        f'macroF1={met["macroF1"]:.4f} | val_wF1={best_wf1:.4f} '
        f'({train_sec/60:.1f}min peak={peak_gb:.1f}GB)', flush=True)
    del model, opt, sched, loader, ds_tr
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return met, pv_val, pv_te

# ---------------- inference ----------------
def predict_df(model, rows, df, classes, l2i, bs, tok):
    """Returns df: utterance_id, true_label, pred_idx, pred_label, prob_<c>..."""
    ds = P6Dataset(rows)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2,
                        collate_fn=lambda b: collate_p6(b, tok.pad_token_id))
    model.eval()
    probs_all = []
    with torch.no_grad():
        for ids, msk, tm, sm, om in loader:
            ids, msk = ids.to(DEVICE), msk.to(DEVICE)
            tm, sm, om = tm.to(DEVICE), sm.to(DEVICE), om.to(DEVICE)
            with torch.autocast('cuda', dtype=torch.float16,
                                enabled=(DEVICE == 'cuda')):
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

# ---------------- post-hoc: ensemble + temp/prior adjustment ----------------
def probs_matrix(pv, classes):
    return pv[[f'prob_{c}' for c in classes]].values

def wmetrics(y_idx, pred_idx):
    return dict(acc=accuracy_score(y_idx, pred_idx),
                wf1=f1_score(y_idx, pred_idx, average='weighted'),
                macroF1=f1_score(y_idx, pred_idx, average='macro'))

def apply_adjust(logp, T, tau, logprior):
    return logp / T - tau * logprior

def posthoc(tag, run_names, splits, classes, l2i, tr):
    """splits: dict name->df; run probs loaded from preds csvs."""
    va, te = splits['val'], splits['test']
    yva = va.true_label.map(l2i).values
    yte = te.true_label.map(l2i).values
    pv = {}
    for rn in run_names:
        f = P6 / tag / f'preds_{rn}_val.csv'
        if f.exists():
            pv[(rn, 'val')] = pd.read_csv(f)
            pv[(rn, 'test')] = pd.read_csv(P6 / tag / f'preds_{rn}_test.csv')
    if not pv:
        return []
    # train class prior
    prior = tr.true_label.map(l2i).value_counts().reindex(range(len(classes)),
                                                        fill_value=0).values
    prior = prior / prior.sum()
    logprior = np.log(np.clip(prior, 1e-8, 1.0))

    rows = []
    # 1) single runs
    singles = {}
    for rn in run_names:
        if (rn, 'val') in pv:
            singles[rn] = pv[(rn, 'val')]
            m = wmetrics(yte, pv[(rn, 'test')].pred_idx.values)
            rows.append(dict(run=rn, variant='single', **m))
    # 2) ensembles on val wF1
    rns = list(singles)
    best_ens, best_vw = None, -1
    cands = []
    if len(rns) >= 2:
        for i in range(len(rns)):
            for j in range(i + 1, len(rns)):
                for w in [0.3, 0.4, 0.5, 0.6, 0.7]:
                    nm = rns[i] + '+' + rns[j] + '@' + str(w)
                    cands.append((nm, {rns[i]: w, rns[j]: 1 - w}))
        if len(rns) >= 3:
            cands.append(('uniform_all', {r: 1 / len(rns) for r in rns}))
    for name, wt in cands:
        pv_a = sum(wt[r] * probs_matrix(singles[r], classes) for r in wt)
        vw = f1_score(yva, pv_a.argmax(1), average='weighted')
        if vw > best_vw:
            best_vw, best_ens = vw, (name, wt)
    ens_test_probs = None
    if best_ens:
        name, wt = best_ens
        pv_te_mix = sum(wt[r] * probs_matrix(pv[(r, 'test')], classes)
                        for r in wt)
        ens_test_probs = pv_te_mix
        m = wmetrics(yte, pv_te_mix.argmax(1))
        rows.append(dict(run=name, variant='ensemble', **m))
        log(f'  [{tag}] best ensemble: {name} val_wF1={best_vw:.4f} '
            f'test_wF1={m["wf1"]:.4f}')
    # 3) temperature + prior adjustment on best single & best ensemble
    def tune_adjust(get_probs_va, get_probs_te, base_name):
        lp_va = np.log(np.clip(get_probs_va(), 1e-9, 1.0))
        adj_cache = {}
        for T in [0.8, 1.0, 1.25]:
            for tau in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]:
                adj = apply_adjust(lp_va, T, tau, logprior)
                pred = adj.argmax(1)
                adj_cache[(T, tau)] = (f1_score(yva, pred, average='weighted'),
                                       f1_score(yva, pred, average='macro'))
        best_wf1_cfg = max(adj_cache, key=lambda k: adj_cache[k][0])
        best_mf_cfg = max(adj_cache, key=lambda k: adj_cache[k][1])
        for sel_name, (T, tau) in [('adj_wf1', best_wf1_cfg),
                                   ('adj_macroF1', best_mf_cfg)]:
            lp_te = np.log(np.clip(get_probs_te(), 1e-9, 1.0))
            pred = apply_adjust(lp_te, T, tau, logprior).argmax(1)
            m = wmetrics(yte, pred)
            rows.append(dict(run=f'{base_name}+{sel_name}', variant='posthoc',
                             T=T, tau=tau, **m))
            log(f'  [{tag}] {base_name}+{sel_name}: T={T} tau={tau} '
                f'test wF1={m["wf1"]:.4f} macroF1={m["macroF1"]:.4f}')
    if rns:
        # best single by val wF1
        best_rn = max(rns, key=lambda r: f1_score(
            yva, singles[r].pred_idx.values, average='weighted'))
        tune_adjust(lambda: probs_matrix(singles[best_rn], classes),
                    lambda: probs_matrix(pv[(best_rn, 'test')], classes),
                    best_rn)
    if ens_test_probs is not None and best_ens:
        name, wt = best_ens
        tune_adjust(
            lambda: sum(wt[r] * probs_matrix(singles[r], classes) for r in wt),
            lambda: ens_test_probs, name)
    return rows

# ---------------- main ----------------
def main():
    log('=' * 72)
    log('PHASE 6 — Context ERC v2 (MELD): WLP + delta pooling + R-Drop + scaling')
    log(f'datasets={P6_DATASETS} runs={sorted(P6_RUNS)} spk={P6_SPK} mirror={MIRROR_ON}')
    log('=' * 72)

    tr = va = te = None
    classes = l2i = None
    sample_cache = {}
    summary = []

    if 'iemocap' in P6_DATASETS:
        log('IEMOCAP requested but not implemented in phase6 yet '
            '(needs transcript tar on Drive). Skipping.')
    if 'meld' not in P6_DATASETS:
        log('No supported dataset selected. Done.'); return

    tag = 'meld'
    tr, va, te = load_meld()
    classes = sorted(tr.true_label.unique())
    l2i = {c: i for i, c in enumerate(classes)}
    log(f'[{tag}] classes={classes}')

    # one tokenization serves all archs (same ids/masks)
    tok0 = AutoTokenizer.from_pretrained('roberta-base')
    splits = {'train': tr, 'val': va, 'test': te}
    sample_cache['roberta'] = get_samples(tag, tok0, splits, 'roberta')
    samples = sample_cache['roberta']

    # ---- run definitions ----
    # arch flags: cls_tgt (run1) | wlp_delta (runs 2,3); rdrop (run3)
    RUNS = {
        '1': dict(name='R1_base_ce', arch='cls_tgt', rdrop=False,
                  model='roberta-base', lr=2e-5, bs=8, accum=4),
        '2': dict(name='R2_wlp_delta', arch='wlp_delta', rdrop=False,
                  model='roberta-base', lr=2e-5, bs=8, accum=4),
        '3': dict(name='R3_wlp_delta_rdrop', arch='wlp_delta', rdrop=True,
                  model='roberta-base', lr=2e-5, bs=8, accum=4),
        '4': None,   # filled after runs 1-3: best arch on roberta-large
    }

    done_mets = {}
    for rk in ['1', '2', '3']:
        if rk not in P6_RUNS:
            continue
        cfg = RUNS[rk]
        preds_exist = all((P6 / tag / f'preds_{cfg["name"]}_{s}.csv').exists()
                          for s in ['val', 'test'])
        if preds_exist:
            log(f'[{tag}/{cfg["name"]}] artifacts found — skipping')
            # recover metrics from preds
            yte = te.true_label.map(l2i).values
            pte = pd.read_csv(P6 / tag / f'preds_{cfg["name"]}_test.csv')
            done_mets[cfg['name']] = dict(
                acc=accuracy_score(yte, pte.pred_idx.values),
                wf1=f1_score(yte, pte.pred_idx.values, average='weighted'),
                macroF1=f1_score(yte, pte.pred_idx.values, average='macro'),
                val_wf1=np.nan, train_min=np.nan, peak_gb=np.nan)
            continue
        met, _, _ = run_finetune(tag, cfg['name'], cfg['arch'], cfg['rdrop'],
                                 cfg['model'], cfg['lr'], cfg['bs'], cfg['accum'],
                                 tr, va, te, samples, classes, l2i)
        done_mets[cfg['name']] = met
        summary.append(dict(dataset=tag, run=cfg['name'], **met))

    # ---- run 4: best of 1-3 on roberta-large ----
    if '4' in P6_RUNS:
        # pick arch by val wF1 among completed base runs
        candidates = []
        for rk, cfg in RUNS.items():
            if rk == '4' or rk not in P6_RUNS or cfg is None:
                continue
            pvf = P6 / tag / f'preds_{cfg["name"]}_val.csv'
            if pvf.exists():
                pv = pd.read_csv(pvf)
                yva = va.true_label.map(l2i).values
                vw = f1_score(yva, pv.pred_idx.values, average='weighted')
                candidates.append((vw, cfg))
        if candidates:
            candidates.sort(key=lambda x: -x[0])
            best_cfg = candidates[0][1]
            r4name = f'R4_large_{best_cfg["arch"]}' + ('_rdrop' if best_cfg['rdrop'] else '')
            preds_exist = all((P6 / tag / f'preds_{r4name}_{s}.csv').exists()
                              for s in ['val', 'test'])
            if preds_exist:
                log(f'[{tag}/{r4name}] artifacts found — skipping')
            else:
                log(f'[{tag}] run4 -> roberta-large arch={best_cfg["arch"]} '
                    f'rdrop={best_cfg["rdrop"]} (val_wF1={candidates[0][0]:.4f})')
                met, _, _ = run_finetune(tag, r4name, best_cfg['arch'],
                                         best_cfg['rdrop'], LARGE_MODEL,
                                         1e-5, 4, 8,
                                         tr, va, te, samples, classes, l2i)
                done_mets[r4name] = met
                summary.append(dict(dataset=tag, run=r4name, **met))
        else:
            log('[meld] run4 skipped — no completed base runs to base arch on')

    # ---- post-hoc ----
    run_names = [c['name'] for c in RUNS.values() if c]
    r4_preds = list((P6 / tag).glob('preds_R4_*_test.csv'))
    run_names += sorted(p.name[len('preds_'):-len('_test.csv')]
                        for p in r4_preds)
    rows = posthoc(tag, run_names, splits, classes, l2i, tr)
    for r in rows:
        summary.append(dict(dataset=tag, **r))

    # ---- report ----
    print('\n' + '=' * 100)
    print('PHASE 6 SUMMARY — MELD (test n=%d)' % len(te))
    print('=' * 100)
    hdr = f'{"run":38s} {"acc":>7s} {"wF1":>7s} {"macroF1":>8s} {"val_wF1":>8s}'
    print(hdr); print('-' * len(hdr))
    base_wf1 = REF_ROWS[0]['wf1']
    for r in REF_ROWS:
        print(f'{r["run"]:38s} {r["acc"]:7.4f} {r["wf1"]:7.4f} '
              f'{r["macroF1"]:8.4f} {r["val_wf1"]:8.4f}')
    for r in summary:
        if 'wf1' not in r:
            continue
        extra = f' T={r["T"]} tau={r["tau"]}' if 'T' in r else ''
        print(f'{r["run"]:38s} {r.get("acc", float("nan")):7.4f} '
              f'{r.get("wf1", float("nan")):7.4f} {r.get("macroF1", float("nan")):8.4f} '
              f'{r.get("val_wf1", float("nan")):8.4f}{extra}')
    print('-' * len(hdr))
    print('--- delta wF1 vs Phase-1 baseline (0.6297) ---')
    for r in summary:
        if 'wf1' in r:
            print(f'  {r["run"]:38s} wF1={r["wf1"]:.4f} '
                  f'(delta {r["wf1"] - base_wf1:+.4f})')

    sdf = pd.DataFrame(summary)
    sdf.to_csv(P6 / tag / 'phase6_summary.csv', index=False)
    persist(P6 / tag / 'phase6_summary.csv')
    log('DONE.')

if __name__ == '__main__':
    main()
