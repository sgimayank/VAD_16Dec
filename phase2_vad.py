#!/usr/bin/env python3
"""
phase2_vad.py — Phase 2: Contextual Affective Surprisal
(word-by-word RoBERTa MLM masking -> NRC-VAD deviation -> error/emotion probes)

Colab :  !git clone --depth 1 https://github.com/sgimayank/VAD_16Dec.git /content/VAD_16Dec
         !python /content/VAD_16Dec/phase2_vad.py
Local  :  python phase2_vad.py --repo /path/to/VAD_16Dec

Required repo layout (or fallbacks):
  artifacts/<ds>/preds_roberta.csv          (test preds, Phase 1)
  artifacts/<ds>/preds_roberta_val.csv      (val preds, Phase 1)
  artifacts/<ds>/cross_model_analysis.csv   (3-model overlap, Phase 1)
  lexicon/unigrams-NRC-VAD-Lexicon-v2.1.txt (preferred) or NRC-VAD-Lexicon-v2.1.txt
Fallback artifact dir: /content/outputs/<ds>/  (current-runtime layout)
Outputs: /content/outputs/<ds>/vad_analysis/*   (or ./outputs/<ds>/vad_analysis locally)
"""
import os, re, gc, sys, json, math, string, random, warnings, argparse, urllib.request, zipfile
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
SEED = 42
random.seed(SEED); np.random.seed(SEED)

# ---------------- config ----------------
ap = argparse.ArgumentParser()
ap.add_argument('--repo', default='/content/VAD_16Dec')
ap.add_argument('--out',  default='/content/outputs')
ap.add_argument('--mlm',  default='roberta-base')
ap.add_argument('--batch', type=int, default=64)
ARGS = ap.parse_args()

REPO = Path(ARGS.repo); OUT = Path(ARGS.out)
DEVICE = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
BATCH_MLM = ARGS.batch
MAX_WORDS = 64

IEM_CLASSES = ['happy', 'sad', 'neutral', 'angry', 'excited', 'frustrated']
MELD_CLASSES = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
DATASET_CFG = {'iemocap': IEM_CLASSES, 'meld': MELD_CLASSES}

STOPWORDS = frozenset('''i me my we our you your he him his she her it its they them their
this that these those am is are was were be been being have has had having do does did doing
a an the and but if or because as until while of at by for with about against between into
through during before after above below to from up down in out on off over under again further
then once here there when where why how all any both each few more most other some such no nor
not only own same so than too very s t can will just don should now'''.split())
PUNCT_STRIP = string.punctuation + '‘’“”–—…'
SEQ_COLS = ['V_act', 'A_act', 'D_act', 'V_pred', 'A_pred', 'D_pred',
            'dV', 'dA', 'dD', 'vad_dist', 'surprisal']
AGG_METRICS = ['dV', 'dA', 'dD', 'vad_dist', 'surprisal']
AGG_STATS = ['mean', 'std', 'max', 'min', 'abs_max', 'absmean', 'last']

print('=' * 70)
print('Phase 2: Contextual Affective Surprisal | device:', DEVICE)
print('=' * 70)

# ---------------- 1. NRC-VAD lexicon ----------------
def load_vad_txt(path):
    """Robust loader: last 3 whitespace-separated floats = V,A,D; rest = term.
    Works for v1 (space-sep, 0..1) and v2.1 (tab-sep, -1..1, incl. MWEs)."""
    out = {}
    for line in open(path, encoding='utf-8', errors='ignore'):
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            v, a, d = float(parts[-3]), float(parts[-2]), float(parts[-1])
        except ValueError:
            continue                      # header / prose lines
        term = ' '.join(parts[:-3]).strip().lower()
        if term:
            out[term] = (v, a, d)
    return out

def find_lexicon():
    cands = [
        REPO / 'lexicon' / 'unigrams-NRC-VAD-Lexicon-v2.1.txt',
        REPO / 'lexicon' / 'NRC-VAD-Lexicon-v2.1.txt',
        Path('/content/data/nrc_lexicon/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt'),
        Path('/content/data/nrc_lexicon/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt'),
        Path('/content/data/NRC-VAD-Lexicon.txt'),
    ]
    cands += sorted(Path('/content/data/nrc_lexicon').rglob('unigrams-NRC-VAD-Lexicon-v2.1.txt')) \
        if Path('/content/data/nrc_lexicon').exists() else []
    seen = set()
    for p in cands:
        if p.exists() and str(p) not in seen:
            seen.add(str(p))
            d = load_vad_txt(p)
            if len(d) > 5000:
                return d, p
            print(f'  lexicon candidate too small/failed: {p} ({len(d)})')
    # last resort: official zip
    try:
        zp = Path('/content/data/NRC-VAD-Lexicon-v2.1.zip')
        print('downloading official NRC-VAD v2.1 zip...')
        urllib.request.urlretrieve('https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip', zp)
        with zipfile.ZipFile(zp) as z:
            z.extractall('/content/data/nrc_vad_zip')
        for p in sorted(Path('/content/data/nrc_vad_zip').rglob('*.txt')):
            if 'MWE' in str(p) or 'OneFilePerDimension' in str(p):
                continue
            d = load_vad_txt(p)
            if len(d) > 5000:
                return d, p
    except Exception as e:
        print('zip fallback failed:', e)
    raise SystemExit('NRC-VAD lexicon not found. Put unigrams-NRC-VAD-Lexicon-v2.1.txt in repo lexicon/ or /content/data/nrc_lexicon/')

VAD, VAD_PATH = find_lexicon()
vals = np.array(list(VAD.values()))
print(f'VAD lexicon: {VAD_PATH} | vocab={len(VAD)} | range=[{vals.min():.3f},{vals.max():.3f}]')
if vals.min() < 0:                                   # v2.1 is [-1,1] -> [0,1]
    VAD = {w: tuple((x + 1) / 2 for x in t) for w, t in VAD.items()}
    print('rescaled [-1,1] -> [0,1]')
for w in ['happy', 'sad', 'excited', 'angry', 'good', 'bad']:
    print(f'  {w}: {VAD.get(w)}')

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

# ---------------- 2. Phase-1 artifacts ----------------
def find_artifact(ds, name):
    for base in [REPO / 'artifacts' / ds, Path(OUT) / ds]:
        p = base / name
        if p.exists():
            return p
    return None

def _coerce_bool(df, col):
    if col in df.columns and df[col].dtype == object:
        df[col] = df[col].astype(str).str.strip().str.lower().isin(['true', '1', 'yes'])
    return df

def load_dataset(ds, classes):
    """Build val/test utterance dfs + preds dfs purely from Phase-1 CSVs."""
    need = ['preds_roberta.csv', 'preds_roberta_val.csv']
    paths = {n: find_artifact(ds, n) for n in ['preds_roberta.csv',
                                             'preds_roberta_val.csv',
                                             'cross_model_analysis.csv']}
    missing = [n for n in need if paths[n] is None]
    if missing:
        print(f'[{ds}] MISSING artifacts: {missing} — looked in {REPO}/artifacts/{ds} and {OUT}/{ds}')
        return None
    test_preds = _coerce_bool(pd.read_csv(paths['preds_roberta.csv']), 'is_correct')
    val_preds  = _coerce_bool(pd.read_csv(paths['preds_roberta_val.csv']), 'is_correct')
    if paths['cross_model_analysis.csv'] is not None:
        ca = _coerce_bool(pd.read_csv(paths['cross_model_analysis.csv']), 'is_correct_roberta')
    else:
        # single-model run: synthesize a phase2-compatible ca frame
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
        print(f'[{ds}] cross_model_analysis.csv absent — synthesized single-model ca')
    val_df  = val_preds[['utterance_id', 'text']].copy()
    test_df = test_preds[['utterance_id', 'text']].copy()
    print(f'[{ds}] val={len(val_df)} test={len(test_df)} | classes={classes}')
    return dict(classes=classes, val=val_df, test=test_df,
                val_preds=val_preds, test_preds=test_preds, ca=ca)

DATASETS = {}
for ds, cls in DATASET_CFG.items():
    d = load_dataset(ds, cls)
    if d: DATASETS[ds] = d
if not DATASETS:
    raise SystemExit('no datasets loaded — check artifacts/')

# ---------------- 3. MLM VAD-deviation engine ----------------
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForMaskedLM

torch.manual_seed(SEED)
mlm_tok = AutoTokenizer.from_pretrained(ARGS.mlm)
mlm = AutoModelForMaskedLM.from_pretrained(ARGS.mlm, attn_implementation='sdpa').to(DEVICE).eval()
MASK_ID = mlm_tok.mask_token_id
print(f'MLM loaded: {ARGS.mlm} on {DEVICE}')

def word_targets(text):
    out = []
    for m in re.finditer(r'\S+', text):
        s, e = m.span()
        clean = m.group(0).strip(PUNCT_STRIP)
        if not clean or not any(ch.isalpha() for ch in clean):
            continue
        key = clean.lower()
        if key in STOPWORDS:
            continue
        form, vad = lex_lookup(key)
        if vad is None:
            continue
        out.append(dict(surface=clean, cs=s, ce=e, key=key, form=form, vad=vad))
    return out

def build_variants(text, utt_id):
    enc = mlm_tok(text, return_offsets_mapping=True, truncation=True,
                  max_length=256, add_special_tokens=True)
    ids = enc['input_ids']; offs = np.asarray(enc['offset_mapping'])
    n_words = len(re.findall(r'\S+', text))
    variants = []
    for w in word_targets(text):
        ti = [i for i in range(len(offs))
              if (offs[i][0] != 0 or offs[i][1] != 0)
              and offs[i][0] < w['ce'] and offs[i][1] > w['cs']]
        if not ti:
            continue
        t0, t1 = ti[0], ti[-1] + 1
        variants.append(dict(utt_id=utt_id, widx=len(variants), word=w['surface'],
                             key=w['key'], form=w['form'], vad=w['vad'],
                             ids=ids[:t0] + [MASK_ID] + ids[t1:], mask_pos=t0,
                             actual_sub_id=ids[t0], total_words=n_words))
    return variants

def run_mlm_batch(variants):
    """Sub-batch MLM forwards — a 200-utt chunk can yield thousands of
    variants; one giant forward OOMs a T4 (logits are [B,L,50265])."""
    out = []
    for i in range(0, len(variants), BATCH_MLM):
        out += _run_mlm_subbatch(variants[i:i + BATCH_MLM])
    return out

def _run_mlm_subbatch(variants):
    if not variants:
        return []
    L = max(len(v['ids']) for v in variants)
    pad = mlm_tok.pad_token_id
    input_ids = torch.full((len(variants), L), pad, dtype=torch.long)
    attn = torch.zeros((len(variants), L), dtype=torch.long)
    mpos = []
    for j, v in enumerate(variants):
        input_ids[j, :len(v['ids'])] = torch.tensor(v['ids'])
        attn[j, :len(v['ids'])] = 1
        mpos.append(v['mask_pos'])
    input_ids, attn = input_ids.to(DEVICE), attn.to(DEVICE)
    mpos_t = torch.tensor(mpos, device=DEVICE)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=(DEVICE == 'cuda')):
        logits = mlm(input_ids=input_ids, attention_mask=attn).logits
    # gather at mask positions BEFORE .float() — avoids materializing [B,L,V] fp32
    gathered = logits[torch.arange(len(variants), device=DEVICE), mpos_t].float()
    probs = torch.softmax(gathered, dim=-1)
    p_act = probs[torch.arange(len(variants), device=DEVICE),
                  torch.tensor([v['actual_sub_id'] for v in variants], device=DEVICE)].cpu().numpy()
    topv, topi = torch.topk(probs, 20, dim=-1)
    topp, topi_np = topv.cpu().numpy(), topi.cpu().numpy()
    out = []
    for j, v in enumerate(variants):
        va, aa, da = v['vad']
        pv = pa = pdd = 0.0; wsum = 0.0
        cand = []
        for pi, tid in zip(topp[j], topi_np[j]):
            ws = mlm_tok.convert_ids_to_tokens(int(tid))
            w = ws.replace('Ġ', '').replace('Ċ', '').strip().strip(PUNCT_STRIP).lower()
            form, vad = lex_lookup(w) if w else (None, None)
            cand.append((ws, w, form, vad))
            if vad is None:
                continue
            pv += pi * vad[0]; pa += pi * vad[1]; pdd += pi * vad[2]; wsum += pi
        if wsum > 0:
            v['V_pred'], v['A_pred'], v['D_pred'] = pv / wsum, pa / wsum, pdd / wsum
        else:
            v['V_pred'] = v['A_pred'] = v['D_pred'] = np.nan
        v['V_act'], v['A_act'], v['D_act'] = va, aa, da
        if np.isnan(v['V_pred']):
            v['dV'] = v['dA'] = v['dD'] = v['vad_dist'] = np.nan
        else:
            v['dV'], v['dA'], v['dD'] = va - v['V_pred'], aa - v['A_pred'], da - v['D_pred']
            v['vad_dist'] = float(np.sqrt(v['dV']**2 + v['dA']**2 + v['dD']**2))
        v['surprisal'] = float(-np.log(max(p_act[j], 1e-12)))
        t1ws, t1w, t1form, t1vad = cand[0]
        v['top1_pred_word'] = t1w if t1w else t1ws
        v['top1_dV'] = (va - t1vad[0]) if t1vad else np.nan
        v['top1_dA'] = (aa - t1vad[1]) if t1vad else np.nan
        v['top1_dD'] = (da - t1vad[2]) if t1vad else np.nan
        out.append(v)
    return out

def aggregate_one(uid, text, g):
    nw = len(re.findall(r'\S+', str(text)))
    rec = {'utterance_id': uid, 'word_count': nw, 'vad_word_count': len(g),
           'vad_word_ratio': len(g) / max(nw, 1)}
    for met in AGG_METRICS:
        s = pd.to_numeric(g[met], errors='coerce') if len(g) else pd.Series(dtype=float)
        rec[f'{met}_mean'] = s.mean() if len(s) else np.nan
        rec[f'{met}_std'] = s.std() if len(s) else np.nan
        rec[f'{met}_max'] = s.max() if len(s) else np.nan
        rec[f'{met}_min'] = s.min() if len(s) else np.nan
        rec[f'{met}_abs_max'] = s.abs().max() if len(s) else np.nan
        rec[f'{met}_absmean'] = s.abs().mean() if len(s) else np.nan
        rec[f'{met}_last'] = s.iloc[-1] if len(s) else np.nan
    for d in 'VAD':
        rec[f'act_{d}_mean'] = pd.to_numeric(g[f'{d}_act'], errors='coerce').mean() if len(g) else np.nan
        rec[f'pred_{d}_mean'] = pd.to_numeric(g[f'{d}_pred'], errors='coerce').mean() if len(g) else np.nan
    return rec

def extract_split(df, ds_tag, split_name):
    vad_dir = OUT / ds_tag / 'vad_analysis'; vad_dir.mkdir(parents=True, exist_ok=True)
    all_var, all_rec = [], []
    B = 200
    for i in range(0, len(df), B):
        sub = df.iloc[i:i+B]
        variants = []
        for uid, txt in zip(sub['utterance_id'], sub['text']):
            variants += build_variants(str(txt), uid)
        done = run_mlm_batch(variants)
        all_var += done
        vd = pd.DataFrame(done) if done else pd.DataFrame()
        for uid, txt in zip(sub['utterance_id'], sub['text']):
            g = vd[vd.utt_id == uid] if len(vd) else vd.iloc[0:0]
            all_rec.append(aggregate_one(uid, txt, g))
        print(f'  [{ds_tag}/{split_name}] {min(i+B, len(df))}/{len(df)} utts | {len(done)} variants', flush=True)
    pd.DataFrame(all_var).to_pickle(vad_dir / f'vad_word_trajectories_{split_name}.pkl')
    feat = pd.DataFrame(all_rec)
    feat.to_csv(vad_dir / f'vad_utterance_features_{split_name}.csv', index=False)
    return feat

FEATS, TRAJS = {}, {}
for tag in DATASETS:
    for split in ['val', 'test']:
        df = DATASETS[tag][split][['utterance_id', 'text']].copy()
        FEATS[(tag, split)] = extract_split(df, tag, split)
        TRAJS[(tag, split)] = pd.read_pickle(OUT / tag / 'vad_analysis' / f'vad_word_trajectories_{split}.pkl')
        print(f'[{tag}/{split}] utt features {FEATS[(tag, split)].shape} | word rows {len(TRAJS[(tag, split)])}')
del mlm; gc.collect()
if DEVICE == 'cuda':
    torch.cuda.empty_cache()

# ---------------- 4. imports for stats/probes ----------------
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import f_classif

def build_xy(tag, split):
    feat = FEATS[(tag, split)]
    preds = DATASETS[tag]['val_preds' if split == 'val' else 'test_preds']
    return feat.merge(preds[['utterance_id', 'is_correct', 'margin', 'true_label']], on='utterance_id')

# ---------------- 5. statistical sweep ----------------
def sweep_dataset(tag):
    classes = DATASETS[tag]['classes']
    feat = FEATS[(tag, 'test')]
    ca = DATASETS[tag]['ca']
    pr = DATASETS[tag]['test_preds']
    probs = pr[['utterance_id'] + [f'prob_{c}' for c in classes]]
    df = feat.merge(ca, on='utterance_id').merge(probs, on='utterance_id')
    fcols = [c for c in feat.columns if c != 'utterance_id']
    outdir = OUT / tag / 'vad_analysis'; outdir.mkdir(exist_ok=True)

    # 1) correct vs incorrect
    rows = []
    for c in fcols:
        a = df.loc[df.is_correct_roberta == True, c].dropna()
        b = df.loc[df.is_correct_roberta == False, c].dropna()
        if len(a) < 30 or len(b) < 30:
            continue
        u = stats.mannwhitneyu(a, b, alternative='two-sided')
        n1, n2 = len(a), len(b)
        rb = 1 - 2 * u.statistic / (n1 * n2)
        d = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-12)
        rows.append(dict(feature=c, p=u.pvalue, rank_biserial=rb, cohens_d=d,
                         mean_correct=a.mean(), mean_incorrect=b.mean()))
    r = pd.DataFrame(rows).sort_values('p') if rows else pd.DataFrame()
    if len(r):
        sig = r[r.p < 0.05].assign(abs_rb=lambda x: x.rank_biserial.abs()).sort_values('abs_rb', ascending=False)
        print(f'\n===== {tag}: correct-vs-incorrect top features (MWU, p<0.05) =====')
        print(sig.head(10)[['feature', 'p', 'rank_biserial', 'cohens_d', 'mean_correct', 'mean_incorrect']].to_string(index=False))
        r.to_csv(outdir / 'vad_correct_vs_incorrect_tests.csv', index=False)

    # 2) bucket means
    bk = df.groupby('agreement_bucket')[['vad_dist_mean', 'dV_absmean', 'dA_absmean',
                                          'dD_absmean', 'surprisal_mean']].mean().round(4)
    print(f'\n===== {tag}: VAD deviation by agreement bucket ====='); print(bk.to_string())
    bk.to_csv(outdir / 'vad_by_bucket.csv')

    # 3) per-class heatmap
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt, seaborn as sns
        hm = df.groupby('true_label')[['dV_mean', 'dA_mean', 'dD_mean', 'vad_dist_mean']].mean()
        plt.figure(figsize=(7, 4)); sns.heatmap(hm, annot=True, fmt='.3f', cmap='RdBu_r', center=0)
        plt.title(f'{tag}: mean VAD deviation by true class'); plt.tight_layout()
        plt.savefig(outdir / 'class_vad_heatmap.png', dpi=150); plt.close()
    except Exception as e:
        print('heatmap skipped:', e)

    # 4) top-5 confusion pairs
    err = pr[~pr.is_correct]
    top_pairs = err.groupby(['true_label', 'pred_label']).size().nlargest(5)
    print(f'\n===== {tag}: VAD profile — confusion pairs vs same-class correct =====')
    comp_rows = []
    for (t, p_), n in top_pairs.items():
        e = df[(df.true_label == t) & (df.pred_roberta == p_)]
        c_ = df[(df.true_label == t) & (df.is_correct_roberta == True)]
        for met in ['vad_dist_mean', 'dV_absmean', 'dA_absmean', 'dD_absmean', 'surprisal_mean']:
            comp_rows.append(dict(true=t, pred=p_, n_err=len(e), metric=met,
                                  err_mean=e[met].mean(), corr_mean=c_[met].mean()))
    comp = pd.DataFrame(comp_rows)
    print(comp.pivot_table(index=['true', 'pred', 'n_err'], columns='metric',
                           values=['err_mean', 'corr_mean']).round(4).to_string())
    comp.to_csv(outdir / 'vad_confusion_pair_compare.csv', index=False)

    # 5) length bins
    df['len_bin'] = pd.cut(df.word_count, [0, 5, 15, 1e9], labels=['short_1-5', 'med_6-15', 'long_16+'])
    print(f'\n===== {tag}: correct-vs-incorrect separation by length bin =====')
    len_rows = []
    for b, g in df.groupby('len_bin', observed=True):
        a = g.loc[g.is_correct_roberta == True, 'vad_dist_mean'].dropna()
        bb = g.loc[g.is_correct_roberta == False, 'vad_dist_mean'].dropna()
        if len(a) < 20 or len(bb) < 20:
            continue
        u = stats.mannwhitneyu(a, bb)
        rb = 1 - 2 * u.statistic / (len(a) * len(bb))
        len_rows.append(dict(bin=str(b), n=len(g), p=u.pvalue, rank_biserial=rb,
                             mean_correct=a.mean(), mean_incorrect=bb.mean()))
    print(pd.DataFrame(len_rows).round(4).to_string(index=False))
    pd.DataFrame(len_rows).to_csv(outdir / 'vad_by_length_bin.csv', index=False)

    # 6) spearman vs margin + high-confidence errors
    print(f'\n===== {tag}: Spearman rho of VAD feats vs classifier margin =====')
    sp_rows = []
    for c in fcols:
        rho, p = stats.spearmanr(df[c], df.margin_roberta)
        sp_rows.append(dict(feature=c, rho=rho, p=p))
    sp = pd.DataFrame(sp_rows).sort_values('p')
    print(sp.head(10).round(4).to_string(index=False))
    sp.to_csv(outdir / 'vad_spearman_margin.csv', index=False)

    err_m = df[df.is_correct_roberta == False]
    hi = err_m[(err_m.margin_roberta > err_m.margin_roberta.median()) &
               (err_m.vad_dist_mean > err_m.vad_dist_mean.median())]
    print(f'  high-confidence errors (margin & vad_dist both above error-median): {len(hi)}/{len(err_m)}')
    hi[['utterance_id', 'true_label', 'pred_roberta', 'margin_roberta',
        'vad_dist_mean', 'surprisal_mean']].head(10).to_csv(outdir / 'high_conf_errors.csv', index=False)

    # 7) qualitative top deviations
    traj = TRAJS[(tag, 'test')]
    if len(traj):
        top_dev = traj.nlargest(30, 'vad_dist').utt_id.unique()[:10]
        print(f'\n===== {tag}: sample high-VAD-deviation misclassified utterances =====')
        got = 0
        for uid in top_dev:
            row = df[df.utterance_id == uid]
            if not len(row) or row.iloc[0].is_correct_roberta:
                continue
            r0 = row.iloc[0]; w = traj[traj.utt_id == uid].nlargest(3, 'vad_dist')
            print(f'\n  {uid} | true={r0.true_label} pred={r0.pred_roberta} '
                  f'margin={r0.margin_roberta:.2f} vad_dist={r0.vad_dist_mean:.3f}')
            print('   text:', str(r0.text)[:160])
            for _, wr in w.iterrows():
                print(f'   word "{wr.word}" [{wr.V_act:.2f},{wr.A_act:.2f},{wr.D_act:.2f}] '
                      f'-> pred "{wr.top1_pred_word}" | dV={wr.dV:.2f} dA={wr.dA:.2f} dD={wr.dD:.2f} '
                      f'surprisal={wr.surprisal:.2f}')
            got += 1
            if got >= 5:
                break

for tag in DATASETS:
    sweep_dataset(tag)

# ---------------- 6. probes ----------------
def run_probes(tag):
    classes = DATASETS[tag]['classes']; ncls = len(classes)
    tr = build_xy(tag, 'val'); te = build_xy(tag, 'test')
    fcols = [c for c in FEATS[(tag, 'test')].columns if c != 'utterance_id']
    Xtr = np.nan_to_num(tr[fcols].values, nan=0.0)
    Xte = np.nan_to_num(te[fcols].values, nan=0.0)
    ytr_err = (~tr.is_correct).astype(int).values
    yte_err = (~te.is_correct).astype(int).values
    l2i = {c: i for i, c in enumerate(classes)}
    ytr_emo = tr.true_label.map(l2i).values
    yte_emo = te.true_label.map(l2i).values

    print(f'\n########## {tag} PROBES ##########  train(val)={Xtr.shape} test={Xte.shape}')

    rf_err = RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                    n_jobs=-1, random_state=SEED).fit(Xtr, ytr_err)
    auc = roc_auc_score(yte_err, rf_err.predict_proba(Xte)[:, 1])
    print(f'\n[RF error-detection] Test ROC-AUC = {auc:.4f}')
    imp = permutation_importance(rf_err, Xte, yte_err, n_repeats=10,
                                 random_state=SEED, scoring='roc_auc', n_jobs=-1)
    order = np.argsort(-imp.importances_mean)
    print('  top-10 features:', [(fcols[i], round(float(imp.importances_mean[i]), 4))
                                for i in order[:10]])

    rf_emo = RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                    n_jobs=-1, random_state=SEED).fit(Xtr, ytr_emo)
    wf1 = f1_score(yte_emo, rf_emo.predict(Xte), average='weighted')
    print(f'[RF emotion-from-VAD-only] Test wF1 = {wf1:.4f}')

    # ---- BiGRU sequential probe ----
    err_map_tr = dict(zip(tr.utterance_id, ytr_err))
    err_map_te = dict(zip(te.utterance_id, yte_err))
    emo_map_tr = dict(zip(tr.utterance_id, ytr_emo))
    emo_map_te = dict(zip(te.utterance_id, yte_emo))

    def seq_pack(split, keep_ids):
        traj = TRAJS[(tag, split)].sort_values(['utt_id', 'widx'])
        seqs, words = {}, {}
        for uid, g in traj.groupby('utt_id', sort=False):
            if uid not in keep_ids:
                continue
            arr = g[SEQ_COLS].values.astype(np.float32)
            if len(arr) > MAX_WORDS:
                arr = arr[:MAX_WORDS]
            seqs[uid] = arr
            words[uid] = g['word'].tolist()[:MAX_WORDS]
        return seqs, words

    seqs_tr, words_tr = seq_pack('val', set(err_map_tr))
    seqs_te, words_te = seq_pack('test', set(err_map_te))
    keys_tr = [u for u in seqs_tr if u in err_map_tr]
    keys_te = [u for u in seqs_te if u in err_map_te]

    allv = np.concatenate([seqs_tr[u] for u in keys_tr]) if keys_tr else np.zeros((1, len(SEQ_COLS)))
    mu, sd = np.nanmean(allv, 0), np.nanstd(allv, 0) + 1e-6
    for u in seqs_tr: seqs_tr[u] = np.nan_to_num((seqs_tr[u] - mu) / sd)
    for u in seqs_te: seqs_te[u] = np.nan_to_num((seqs_te[u] - mu) / sd)

    def tensorize(seqs, keys, idxs):
        xs = [seqs[keys[i]] for i in idxs]
        L = max(len(x) for x in xs)
        X = np.zeros((len(xs), L, len(SEQ_COLS)), np.float32)
        M = np.zeros((len(xs), L), bool)
        for i, x in enumerate(xs):
            X[i, :len(x)] = x; M[i, :len(x)] = True
        return torch.tensor(X).to(DEVICE), torch.tensor(M).to(DEVICE)

    class BiGRUAttn(nn.Module):
        def __init__(self, d, h, nout):
            super().__init__()
            self.gru = nn.GRU(d, h, batch_first=True, bidirectional=True)
            self.att = nn.Linear(h * 2, 1); self.head = nn.Linear(h * 2, nout)
        def forward(self, x, mask):
            o, _ = self.gru(x)
            a = self.att(o).squeeze(-1).masked_fill(~mask, -1e9)
            w = torch.softmax(a, 1)
            return self.head((o * w.unsqueeze(-1)).sum(1)), w

    def train_gru(nout, ymap, keys, seqs, epochs=30, bs=64, lr=1e-3):
        rng = np.random.RandomState(SEED)
        perm = rng.permutation(len(keys)); n_in = int(0.85 * len(perm))
        itr, iva = perm[:n_in], perm[n_in:]
        model = BiGRUAttn(len(SEQ_COLS), 64, nout).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        lossf = nn.BCEWithLogitsLoss() if nout == 1 else nn.CrossEntropyLoss()
        y_all = np.array([ymap[u] for u in keys])
        best, bad, best_state = -1.0, 0, None
        for ep in range(epochs):
            model.train()
            for b in range(0, len(itr), bs):
                bi = itr[b:b+bs]
                X, M = tensorize(seqs, keys, bi)
                yb = torch.tensor(y_all[bi], dtype=torch.float32 if nout == 1 else torch.long).to(DEVICE)
                logits, _ = model(X, M)
                loss = lossf(logits.squeeze(-1) if nout == 1 else logits, yb)
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval(); pv = []
            with torch.no_grad():
                for b in range(0, len(iva), bs):
                    X, M = tensorize(seqs, keys, iva[b:b+bs])
                    lo, _ = model(X, M); pv.append(lo.cpu().numpy())
            pv = np.concatenate(pv)
            if nout == 1:
                met = roc_auc_score(y_all[iva], 1 / (1 + np.exp(-pv[:, 0])))
            else:
                met = f1_score(y_all[iva], pv.argmax(1), average='weighted')
            if met > best:
                best, bad = met, 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 5:
                    break
        model.load_state_dict(best_state); model.to(DEVICE); model.eval()
        return model

    def gru_predict(model, seqs, keys):
        pv = []
        with torch.no_grad():
            for b in range(0, len(keys), 64):
                X, M = tensorize(seqs, keys, list(range(b, min(b + 64, len(keys)))))
                lo, _ = model(X, M); pv.append(lo.cpu().numpy())
        return np.concatenate(pv)

    m_err = train_gru(1, err_map_tr, keys_tr, seqs_tr)
    pe = 1 / (1 + np.exp(-gru_predict(m_err, seqs_te, keys_te)[:, 0]))
    yte_err_seq = np.array([err_map_te[u] for u in keys_te])
    print(f'[BiGRU error-detection] Test ROC-AUC = {roc_auc_score(yte_err_seq, pe):.4f}')

    m_emo = train_gru(ncls, emo_map_tr, keys_tr, seqs_tr)
    po = gru_predict(m_emo, seqs_te, keys_te)
    yte_emo_seq = np.array([emo_map_te[u] for u in keys_te])
    print(f'[BiGRU emotion-from-seq] Test wF1 = {f1_score(yte_emo_seq, po.argmax(1), average="weighted"):.4f}')

    print('  attention-focused words (sample):')
    shown = 0
    for i, uid in enumerate(keys_te[:200]):
        if shown >= 5:
            break
        X, M = tensorize(seqs_te, keys_te, [i])
        with torch.no_grad():
            _, w = m_emo(X, M)
        wa = w[0].cpu().numpy()
        order = np.argsort(-wa)[:3]
        wl = words_te.get(uid, [])
        print(f'    {uid}: ' + ', '.join(f'"{wl[j] if j < len(wl) else "?"}"({wa[j]:.2f})' for j in order))
        shown += 1
    del m_err, m_emo; gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()

for tag in DATASETS:
    run_probes(tag)

# ---------------- 7. late fusion + summary ----------------
class FusionMLP(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, n))
    def forward(self, x): return self.net(x)

def run_fusion(tag):
    classes = DATASETS[tag]['classes']; ncls = len(classes)
    tr = build_xy(tag, 'val'); te = build_xy(tag, 'test')
    tr_p = DATASETS[tag]['val_preds'].set_index('utterance_id').loc[tr.utterance_id]
    te_p = DATASETS[tag]['test_preds'].set_index('utterance_id').loc[te.utterance_id]
    P_tr = tr_p[[f'prob_{c}' for c in classes]].values.astype(np.float32)
    P_te = te_p[[f'prob_{c}' for c in classes]].values.astype(np.float32)
    fcols = [c for c in FEATS[(tag, 'test')].columns if c != 'utterance_id']
    F_tr = np.nan_to_num(tr[fcols].values.astype(np.float32), nan=0.0)
    F_te = np.nan_to_num(te[fcols].values.astype(np.float32), nan=0.0)
    l2i = {c: i for i, c in enumerate(classes)}
    ytr = tr.true_label.map(l2i).values; yte = te.true_label.map(l2i).values

    mu, sd = F_tr.mean(0), F_tr.std(0) + 1e-6
    Ftr_n, Fte_n = (F_tr - mu) / sd, (F_te - mu) / sd
    Fsc, _ = f_classif(Ftr_n, ytr)
    top = np.argsort(-Fsc)[:15]
    sel = [fcols[i] for i in top]
    print(f'\n[{tag}] fusion VAD features (val-selected):', sel)
    Xtr = np.hstack([P_tr, Ftr_n[:, top]]); Xte = np.hstack([P_te, Fte_n[:, top]])

    rng = np.random.RandomState(SEED); perm = rng.permutation(len(Xtr))
    n_in = int(0.85 * len(perm)); itr, iva = perm[:n_in], perm[n_in:]

    lr = LogisticRegression(max_iter=1000).fit(Xtr[itr], ytr[itr])

    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr)
    def train_mlp(idxs_tr, idxs_va=None, epochs=40):
        model = FusionMLP(Xtr.shape[1], ncls).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss(); best, bad, bs, bep = -1, 0, None, 0
        for ep in range(epochs):
            model.train()
            p = torch.randperm(len(idxs_tr))
            for b in range(0, len(p), 64):
                bi = idxs_tr[torch.as_tensor(p[b:b+64])]
                loss = ce(model(Xt[bi].to(DEVICE)), yt[bi].to(DEVICE))
                opt.zero_grad(); loss.backward(); opt.step()
            if idxs_va is not None:
                model.eval()
                with torch.no_grad():
                    pv = model(Xt[idxs_va].to(DEVICE)).argmax(1).cpu().numpy()
                m = f1_score(yt[idxs_va].numpy(), pv, average='weighted')
                if m > best:
                    best, bad, bs, bep = m, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}, ep + 1
                else:
                    bad += 1
                    if bad >= 5:
                        break
        return bep

    best_ep = train_mlp(itr, iva)
    model = FusionMLP(Xtr.shape[1], ncls).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    for ep in range(max(best_ep, 1)):
        model.train()
        p = torch.randperm(len(Xtr))
        for b in range(0, len(p), 64):
            bi = torch.as_tensor(p[b:b+64])
            loss = ce(model(Xt[bi].to(DEVICE)), yt[bi].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        fus_va = model(Xt[iva].to(DEVICE)).argmax(1).cpu().numpy()
        fus_te = model(torch.tensor(Xte).to(DEVICE)).argmax(1).cpu().numpy()
    lr_te = lr.predict(Xte)

    base_te = te_p['pred_label'].map(l2i).values
    base_va = DATASETS[tag]['val_preds'].set_index('utterance_id').loc[tr.utterance_id, 'pred_label'].map(l2i).values
    margin_va = tr_p['margin'].values
    margin_te = te['margin'].values

    def wf1(a, b): return f1_score(a, b, average='weighted')

    print(f'\n===== {tag}: fusion comparison (test) =====')
    print(f'  roberta baseline      : wF1={wf1(yte, base_te):.4f} acc={accuracy_score(yte, base_te):.4f}')
    print(f'  +LR fusion            : wF1={wf1(yte, lr_te):.4f} acc={accuracy_score(yte, lr_te):.4f}')
    print(f'  +MLP fusion           : wF1={wf1(yte, fus_te):.4f} acc={accuracy_score(yte, fus_te):.4f}')

    best_thr, best_sc = 0.0, -1
    for thr in np.arange(0.05, 0.95, 0.05):
        gated = np.where(margin_va[iva] < thr, fus_va, base_va[iva])
        sc = wf1(ytr[iva], gated)
        if sc > best_sc:
            best_sc, best_thr = sc, thr
    gated_te = np.where(margin_te < best_thr, fus_te, base_te)
    low = margin_te < best_thr
    print(f'  gating (margin<{best_thr:.2f}): test wF1={wf1(yte, gated_te):.4f} '
          f'on {low.mean()*100:.0f}% low-margin utts | low-margin-only wF1={wf1(yte[low], gated_te[low]):.4f}')
    return dict(tag=tag, base_wf1=wf1(yte, base_te), lr_wf1=wf1(yte, lr_te),
                mlp_wf1=wf1(yte, fus_te), gated_wf1=wf1(yte, gated_te), thr=best_thr)

FUSION_RESULTS = [run_fusion(tag) for tag in DATASETS]
print('\n================ EXECUTIVE SUMMARY ================')
for r_ in FUSION_RESULTS:
    print(f"{r_['tag']}: roberta={r_['base_wf1']:.4f} | +LR={r_['lr_wf1']:.4f} | "
          f"+MLP={r_['mlp_wf1']:.4f} | gated(m<{r_['thr']:.2f})={r_['gated_wf1']:.4f}")
print('\nAll VAD artifacts in', OUT)
print('DONE.')
