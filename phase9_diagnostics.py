#!/usr/bin/env python3
"""
Phase 9 — inference-only context diagnostics on trained Phase-7 checkpoints.

Question: does the trained model actually USE dialogue context — semantically,
positionally, or barely at all? Seven probe conditions re-build test inputs
with controlled corruptions and measure wF1/macroF1 deltas vs control:

  control         k=4 past + k=2 future, exactly as trained (sanity anchor)
  noctx           target utterance alone — how much does context matter at all?
  pastonly        k=4 past, no future — isolates backward-context value
  futureonly      no past, k=2 future — isolates forward-context value
  reduced_k2      k=2 past + k=1 future — width sensitivity
  shuffled_past   same past turns, permuted order — positional vs semantic use
  wrong_dialogue  context drawn from a random foreign dialogue — semantic use

Runs inference ONLY (minutes on L4) against the seed-42 checkpoints already
mirrored in Drive. Reuses phase7_erc as a module (data loaders, CleanModel,
predict_df, mirror persistence).

Env: P9_RUN (run name whose ckpt to load, default final_three_seed_run_clean_large)
     P9_DATASETS (default meld,iemocap)
"""
import os, json, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, accuracy_score
from transformers import AutoTokenizer

import phase7_erc as p7   # import runs mirror-restore: ckpts land locally

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE, '|',
      torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', flush=True)

RUN = os.environ.get('P9_RUN', 'final_three_seed_run_clean_large')
DATASETS = [d.strip() for d in os.environ.get('P9_DATASETS', 'meld,iemocap').split(',')]
P9 = p7.WIN / 'phase9'
P9.mkdir(parents=True, exist_ok=True)

def log(m):
    print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)

# ---------------- ablated sample construction ----------------
def build_diag_rows(df_target, ctx_df, tok, spk_mode, past_k, fut_k,
                    shuffle_past=False, wrong_dlg=False, seed=0):
    """phase7 build_samples_for_split with ablation knobs. Reuses
    p7.assemble_v2 (budget packing, masks) with patched PAST_K/FUT_K globals
    so the control condition reconstructs the training inputs exactly."""
    rng = random.Random(seed)
    p7.PAST_K, p7.FUT_K = past_k, fut_k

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
    dlg_ids = sorted(dlg_turns)

    out = []
    for r in df_target.itertuples():
        ts = dlg_turns.get(r.dlg_id)
        i = dlg_pos.get(r.dlg_id, {}).get(r.utterance_id)
        if ts is None or i is None:
            past, fut, tgt = [], [], None
        elif wrong_dlg:
            # foreign context: random anchor in a random other dialogue
            other = rng.choice([d for d in dlg_ids if d != r.dlg_id])
            ots = dlg_turns[other]
            j = rng.randrange(len(ots))
            past, fut, tgt = ots[max(0, j - 50):j], ots[j + 1:j + 51], ts[i]
        else:
            past, fut, tgt = ts[max(0, i - 50):i], ts[i + 1:i + 51], ts[i]
        if shuffle_past and len(past) >= 2:
            # permute ONLY the last past_k turns: same set, scrambled order
            k = min(past_k, len(past))
            head, tail = list(past[:-k]), list(past[-k:])
            rng.shuffle(tail)
            past = head + tail
        if past_k == 0:
            past = []
        if fut_k == 0:
            fut = []
        out.append(p7.assemble_v2(r, tgt, past, fut, turn_ids, tok, spk_mode))
    return out

CONDITIONS = [
    ('control',        dict(past_k=4, fut_k=2)),
    ('noctx',          dict(past_k=0, fut_k=0)),
    ('pastonly',       dict(past_k=4, fut_k=0)),
    ('futureonly',     dict(past_k=0, fut_k=2)),
    ('reduced_k2',     dict(past_k=2, fut_k=1)),
    ('shuffled_past',  dict(past_k=4, fut_k=2, shuffle_past=True)),
    ('wrong_dialogue', dict(past_k=4, fut_k=2, wrong_dlg=True)),
]

def run_dataset(tag):
    log(f'--- {tag} ---')
    if tag == 'iemocap':
        tr, va, te, ctx_map = p7.load_iemocap()
        spk_mode = 'relative' if p7.P7_SPK == 'auto' else p7.P7_SPK
    else:
        tr, va, te, ctx_map = p7.load_meld()
        spk_mode = 'names' if p7.P7_SPK == 'auto' else p7.P7_SPK

    ckpt_path = p7.P7 / tag / f'ckpt_{RUN}.pt'
    if not ckpt_path.exists():
        log(f'[{tag}] checkpoint missing: {ckpt_path} — skipped')
        return []
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    classes = ckpt['classes']
    l2i = {c: i for i, c in enumerate(classes)}
    tok = AutoTokenizer.from_pretrained(ckpt['model'])
    model = p7.CleanModel(ckpt['model'], len(classes)).to(DEVICE)
    model.load_state_dict({k: v.to(DEVICE) for k, v in ckpt['state'].items()})
    model.eval()
    log(f'[{tag}] loaded ckpt {RUN} (classes={len(classes)})')

    yte = te.true_label.map(l2i).values
    rows_out = []
    for cname, kw in CONDITIONS:
        t0 = time.time()
        rows = build_diag_rows(te, ctx_map['test'], tok, spk_mode, seed=0, **kw)
        pv = p7.predict_df(model, rows, te, classes, l2i, 32, tok, is_verb=False)
        wf1 = f1_score(yte, pv.pred_idx.values, average='weighted')
        mf1 = f1_score(yte, pv.pred_idx.values, average='macro')
        acc = accuracy_score(yte, pv.pred_idx.values)
        rows_out.append(dict(dataset=tag, condition=cname, acc=round(acc, 4),
                             wf1=round(wf1, 4), macroF1=round(mf1, 4)))
        log(f'[{tag}/{cname}] acc={acc:.4f} wF1={wf1:.4f} macroF1={mf1:.4f} '
            f'({(time.time()-t0)/60:.1f}min)')
    del model
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return rows_out

def main():
    log('=' * 72)
    log(f'PHASE 9 — context diagnostics on {RUN}')
    log('=' * 72)
    allrows = []
    for tag in DATASETS:
        try:
            allrows.extend(run_dataset(tag))
        except Exception as e:
            log(f'[{tag}] FAILED: {type(e).__name__}: {e}')
    if not allrows:
        log('nothing produced')
        return
    df = pd.DataFrame(allrows)
    for tag in df.dataset.unique():
        sub = df[df.dataset == tag].copy()
        base = sub.loc[sub.condition == 'control', 'wf1']
        base = float(base.iloc[0]) if len(base) else float('nan')
        sub['d_wf1_vs_control'] = (sub.wf1 - base).round(4)
        print(f'\n===== PHASE 9 — {tag} (ckpt {RUN}) =====', flush=True)
        print(sub[['condition', 'acc', 'wf1', 'macroF1', 'd_wf1_vs_control']]
              .to_string(index=False), flush=True)
    f = P9 / f'phase9_diagnostics_{RUN}.csv'
    df.to_csv(f, index=False)
    p7.persist(f)
    j = P9 / f'phase9_diagnostics_{RUN}.json'
    json.dump(allrows, open(j, 'w'), indent=1)
    p7.persist(j)
    log('DONE.')

if __name__ == '__main__':
    main()
