# Results Log — VAD_16Dec

Running record of experiment outcomes. All numbers are single-seed (42),
canonical splits (IEMOCAP test=S5 via emotions.json; MELD official dev/test).

## Baselines (Phase 1, roberta-base only)

| dataset | acc | wF1 | macroF1 |
|---|---|---|---|
| iemocap | 0.5549 | 0.5515 | 0.5371 |
| meld    | 0.6391 | 0.6297 | 0.4526 |

Note: Phase-1 val split is a random 10% of S1–S4 (train=5182/val=576/test=1622;
MELD 9989/1109/2610). Run-to-run seed variance observed ≈ ±0.01 wF1.

## Phase 2 — Contextual Affective Surprisal (VAD deviation probes + fusion)

**Verdict: NEGATIVE for fusion; weak univariate signal exists.**

- Correct-vs-incorrect separation (MWU, test): IEMOCAP top features
  `dA_max`/`dD_max`/`surprisal_*` (p~1e-5..1e-3, |rb|~0.09–0.15);
  MELD `word_count`/`dV_min`/`dV_abs_max` (p~1e-9..1e-7).
- Separation concentrated in SHORT utterances (1–5 words) and specific
  confusion pairs — clearest: IEMOCAP `happy→excited` (err dV_absmean 0.178
  vs 0.131, vad_dist 0.273 vs 0.206, surprisal 5.35 vs 4.30).
- Probes (train=val → test): RF error-AUC 0.564/0.545; BiGRU 0.549/0.513
  (BiGRU does NOT beat aggregates). Emotion-from-VAD wF1 0.271/0.366.
- Late fusion HURT everywhere: IEMOCAP 0.5515→LR 0.5490 / MLP 0.5099 /
  gated 0.5392; MELD 0.6297→0.6237 / 0.3225 / 0.6227.
- Qualitative word-level examples are striking ("weak"→"big" dV=−0.60,
  "drunk"→"jewish" dV=−0.72, "sacred"→"worthless" dV=+0.65) — signal
  exists per-token but does not aggregate into classification gains.
- Caveats: fusion gate/feature-selection tuned on in-sample val;
  permutation importance scored on test; BiGRU AUC on covered-word subset
  only. Fine for exploration; fix before publication.

## Phase 3 — Multi-Task VAD Injection (lexicon-mean targets, lite variant)

**Verdict: IEMOCAP dead; MELD marginal positive (within seed noise on wF1,
consistent on macroF1/rare classes).**

Loss = CE + λ·MSE on standardized utterance-mean (V,A,D) from lexicon
(same content-word selection as Phase 2, NO MLM — target is deterministic
from input, so vad_r2 measures lexical regression, not emotion grounding).
λ selected on val wF1 (post-audit fix; the run below used test-selection,
but all λ metrics are reported so conclusions are unchanged).

### IEMOCAP (test n=1622)

| λ | val wF1 | test acc | test wF1 | test macroF1 | vad_r2(V/A/D) |
|---|---|---|---|---|---|
| 0.0 | 0.5633 | 0.5647 | 0.5621 | 0.5489 | −0.27/−0.10/−0.07 |
| 0.1 | 0.5860 | 0.5635 | 0.5600 | 0.5460 | 0.35/0.28/0.28 |
| 0.3 | 0.5878 | 0.5617 | 0.5602 | 0.5473 | 0.59/0.50/0.54 |
| 1.0 | 0.5717 | 0.5697 | 0.5676 | 0.5526 | 0.75/0.71/0.70 |

Val-best = λ=0.3 → test 0.5602 ≈ baseline. Test-best λ=1.0 (0.5676) is
val-inconsistent → noise. Confusion pairs at λ=1.0: happy→excited WORSE
(38→47), frustrated→angry better (58→50) but angry→frustrated worse
(37→45). **No reliable gain.**

### MELD (test n=2610)

| λ | val wF1 | test acc | test wF1 | test macroF1 | vad_r2(V/A/D) |
|---|---|---|---|---|---|
| 0.0 | 0.5999 | 0.6575 | 0.6363 | 0.4443 | −0.10/−0.06/−0.04 |
| 0.1 | 0.6006 | 0.6559 | 0.6412 | 0.4761 | 0.39/0.33/0.36 |
| 0.3 | 0.5960 | 0.6563 | 0.6353 | 0.4415 | 0.52/0.47/0.46 |
| 1.0 | 0.5881 | 0.6444 | 0.6191 | 0.4002 | 0.70/0.64/0.66 |

Val & test agree: best = **λ=0.1** → +0.005 wF1, **+0.032 macroF1**.
Rare-class recall gains: disgust 0.13→0.22, fear 0.06→0.16,
surprise 0.55→0.58, joy 0.59→0.62. Errors INTO neutral drop
(joy→neutral 96→91, anger→neutral 92→81, sadness→neutral 97→86);
errors FROM neutral rise slightly. λ=0 baseline itself ran +0.007 above
Phase-1 (seed variance) — treat wF1 gain as marginal, macroF1 pattern
as the more interesting signal.

### Phase-3 artifacts
`/content/outputs/phase3/phase3_multitask_results.csv` +
`<ds>/phase3_preds_lam{λ}.csv` (pre-fix run saved only test-best λ;
post-fix code saves all λ).

## Phase 5 — Context ERC: speaker-aware context + target-span pooling + EACL + dialogue CRF

**Verdict: REAL WIN — dialogue context is the improvement. EACL helps val
but does not transfer to test. Dialogue CRF is a null result on both
datasets.**

Setup: roberta-base, `max_length=384`, speaker-tagged turns, target-span
mean-pool ⊕ CLS → MLP(256). Context built from full dialogue pool (no
label leakage). IEMOCAP test=S5 (n=1622), MELD test n=2610. Single seed.

### IEMOCAP (6-class)

| run | val wF1 | test acc | test wF1 | test macroF1 | Δ wF1 vs P1 |
|---|---|---|---|---|---|
| P1 baseline | — | 0.5549 | 0.5515 | 0.5371 | — |
| A past_only | 0.6816 | 0.6541 | 0.6498 | 0.6269 | **+0.098** |
| B past_future | 0.7155 | 0.6689 | **0.6666** | **0.6510** | **+0.115** |
| C +EACL | **0.7262** | 0.6517 | 0.6489 | 0.6282 | +0.097 |
| D +BiGRU-CRF | 0.7202 | 0.6578 | 0.6551 | 0.6336 | +0.104 |

Top confusion pairs (test counts): happy→excited 42→48(B)/47(C)/47(D)
(context did NOT fix this pair — slightly worse than baseline);
frustrated→angry 54→49/47/44 (improves down the ladder);
angry→frustrated 38→34/40/41.

### MELD (7-class)

| run | val wF1 | test acc | test wF1 | test macroF1 | Δ wF1 vs P1 |
|---|---|---|---|---|---|
| P1 baseline | — | 0.6391 | 0.6297 | 0.4526 | — |
| A past_only | 0.6155 | 0.6467 | 0.6358 | 0.4572 | +0.006 |
| B past_future | **0.6219** | **0.6490** | **0.6414** | **0.4675** | **+0.012** |
| C +EACL | 0.6197 | 0.6425 | 0.6350 | 0.4650 | +0.005 |
| D +BiGRU-CRF | 0.6156 | 0.6418 | 0.6354 | 0.4579 | +0.006 |

MELD confusion pairs: joy→neutral 88→92/90/83; sadness→neutral
79→72/73/62 (CRF best); anger→neutral 78→68/75/65; fear recall
0.20→0.14/0.20/0.14; disgust recall 0.147→0.235(B)/0.206/0.191.

### Interpretation

- **Context + target-span pooling is the win**: +0.115 wF1 IEMOCAP,
  +0.012 MELD (MELD baseline already strong; gains concentrated in
  macroF1 +0.015 and several→neutral error reduction).
- **EACL (Run C)**: best val wF1 on IEMOCAP (0.7262) but worst-ish test —
  val is same-session random split, test is unseen S5 → the contrastive
  objective overfits session-specific structure. Not a reliable gain.
- **CRF (Run D)**: transition matrices ≈ uniform on BOTH datasets
  (inertia 0.163 vs random 0.167 IEMOCAP; 0.142 vs 0.143 MELD). BiGRU
  passes emissions through; emotion-transition structure adds nothing
  once contextual embeddings exist. Genuine null result.
- Caveat: single seed; IEMOCAP val→test gap (~0.06–0.08) means val-best
  ≠ test-best. B_past_future is the honest headline model.

### Phase-5 artifacts
`outputs/win_victory/phase5/<ds>/{ckpt_*,preds_*,crf_*}` +
`phase5_summary.csv`; token caches in `p5_cache/`.

## Phase 4 — Layer-Wise Depth Analysis (COMPLETE)

**Verdict: essentially NULL — layer-depth manipulation gives ±0.01 wF1
with no consistent winner. The frozen-probe mid-band advantage does NOT
transfer to fine-tuning. WLP learned weights ≈ uniform everywhere.**

Part 1 (frozen probes, test wF1, mlp head): mid_band / band_concat beat
the final layer consistently — e.g. IEMOCAP large mid_band 0.547 vs
L24-final 0.529; MELD large mid_band 0.622 vs L24 0.609; k_best by val
= 9 (base) / 12–15 (large).

Part 2 (fine-tuning, test wF1):

| dataset | model | final_layer | truncated_mid_upper | weighted_layer_pooling |
|---|---|---|---|---|
| iemocap | base | 0.5416 | 0.5473 (k=9) | 0.5490 |
| iemocap | large | **0.5524** | 0.5427 (k=12) | 0.5448 |
| meld | base | 0.6300 | 0.6319 (k=9) | 0.6298 |
| meld | large | **0.6504** | 0.6368 (k=15) | 0.6421 |

- Mid-layer variants help ONLY iemocap/base (+0.006–0.007 — within seed
  noise ±0.01). On large and on MELD, `final_layer` wins or ties.
- WLP learned layer weights ≈ uniform on every combo (base ~0.25 each;
  large 0.124–0.128 across L3–L24) — no preferred depth band emerges
  once the full network is trainable.
- Part-3 ensembles (prob averaging, val-tuned α): no gain over best
  single (iemocap 0.5561 vs 0.5524; meld 0.6461 vs 0.6504).
- Confusion-pair deltas are small and inconsistent across variants.

Implication for Phase 6: the WLP-delta architecture tests a *different*
mechanism (token-level layer mixing + speaker-relative deltas under
dialogue context), so it stays in the ladder — but Phase-4 evidence says
layer-mixing alone is weak; expectations tempered.

Artifacts: `MyDrive/p4_artifacts/layer_analysis/` (other instance's
Drive) — download into `win_victory/layer_analysis/` when convenient.

## Phase 6 — Context ERC v2 on MELD (WLP + delta pooling + R-Drop + large + post-hoc)

**Verdict: best MELD result yet (0.6589 wF1 / ~0.50 macroF1 ensemble),
but the credit goes to roberta-large + R-Drop + ensembling — NOT to the
WLP+delta architecture, which underperformed plain CE on base.**

Setup: past_future ctx (k=4+2, max_len=384), speaker names, seed=42,
fresh Drive-free Colab instance. MELD official splits (already
dialogue-disjoint — no val fix needed). Test n=2610.

| run | arch | test acc | wF1 | macroF1 | val wF1 | train_min |
|---|---|---|---|---|---|---|
| P1 baseline (ref) | — | 0.6391 | 0.6297 | 0.4526 | — | — |
| P5-B (ref) | base ctx CE | 0.6490 | 0.6414 | 0.4675 | 0.6219 | — |
| R1 | base cls+target CE | 0.6563 | 0.6524 | 0.4655 | 0.6257 | 8.7 |
| R2 | base wlp_delta CE | 0.6490 | 0.6396 | 0.4564 | 0.6203 | 9.0 |
| R3 | base wlp_delta +RDrop | 0.6571 | 0.6475 | 0.4675 | 0.6366 | 15.4 |
| R4 | large wlp_delta +RDrop | 0.6628 | 0.6570 | **0.5015** | 0.6742 | 90.7 |
| R1+R4 ens@0.5 | prob avg | 0.6655 | 0.6587 | 0.4943 | — | — |
| ens + adj_wf1 | T=1.0 tau=0.1 | 0.6632 | **0.6589** | 0.4990 | — | — |

Findings:
- **roberta-large = biggest single lever**: R4 vs R1 → +0.005 wF1,
  **+0.036 macroF1** (rare classes benefit most).
- **WLP+delta on base HURT** (−0.013 vs R1) — consistent with Phase-4
  layer-mix null; delta pooling did not compensate at base scale.
  R-Drop recovered +0.008 over R2 → consistency regularization helps.
- Best single = R4; best overall = R1+R4 ensemble + light logit adjust.
- Post-hoc (T, tau) tuning: negligible (+0.0002 wF1).
- Caveats: single seed; MELD only; R4 took ~90 min on T4.

Artifacts: `win_victory/phase6/meld/` (preds CSVs + summary) — synced
from the fresh instance; checkpoints remain on its Drive (`p6_artifacts`).

## Phase 7 — Clean context ERC (WLP+delta dropped) + MLM verbalizer head — IN FLIGHT

**Design (advisor-flagged confound fix):** Phase-6 R4 inherited the
WLP+delta head that *lost* −0.013 wF1 on roberta-base (R2 vs R1). Phase 7
drops WLP/delta entirely and tests the clean recipe + a novel head.

Script: `phase7_erc.py` (P7_HEAD = clean|verbalizer|both; P7_SEED for
multi-seed; Drive-free, skip-if-done, mirror auto).

- **clean**: `concat(h_cls, mean_pool(last_hidden, target_mask))` →
  Linear(2D→256)→LN→GELU→**Multi-Sample-Dropout(5)**→Linear(C).
- **verbalizer**: same `past_future` window + cloze suffix
  `Overall, {speaker} feels <mask>.` → pretrained MLM `lm_head` logits at
  `<mask>`, averaged over 1–2 single-token verbalizers per class
  (Phase-4-motivated: top layers are MLM-specialized — align ERC with
  them instead of bypassing).
- Both heads: **R-Drop** α=1.0 symmetric KL (fp32) + CE.
- **IEMOCAP now uses SESSION-DISJOINT split**: Train=S1–S3 / Val=S4 /
  Test=S5 (fixes Phase-5's same-dialogue val leak); `[SELF]`/`[OTHER]`
  relative speaker tags; stage-aware context pools (train ctx=S1–3,
  val ctx=S1–4, test ctx=S5). NOTE: not comparable to Phase-5's 0.6666 —
  different val protocol; Phase-1 test=S5 still comparable.
- T4-safe: fp16 + grad checkpointing + bs=4×accum=8, lr=1e-5, LLRD=0.95,
  early stop patience=2/max 6 epochs on val wF1.
- Runs: clean seed42 on T4; verbalizer seed42 on L4; clean seeds 100/2024
  queued on spare L4 (seed-aware filenames `*_s<N>`; seed42 keeps legacy).

## Phase 8 — Qwen2.5-7B causal LLM ERC — BASELINE COMPLETE (A100, BF16-LoRA)

Script: `phase8_llm_erc.py` (A100 instance; USE_4BIT=0 → BF16-LoRA,
1 → 4-bit QLoRA).

- **InstructERC-style lever** (Qwen2.5-7B-Instruct replaces LLaMA2-7B).
  Classification-by-verbalizer: single batched forward pass, first-token
  logits over label words (verified distinct in Qwen tokenizer),
  completion-only causal-LM loss + `<|im_end|>` termination. NO
  model.generate().
- Same splits as Phase 7 (MELD official / IEMOCAP session-disjoint),
  same k=4 past + k=2 future context parity with encoders.
- **Methodological controls (advisor review)**: neutral label-listing
  system prompts only (no pair hints — avoids soft leakage); MELD
  speaker-anonymization contamination check — test inference run twice,
  named vs per-dialogue `Speaker_1/2/...`, delta logged (ONE data point;
  deeper contamination analysis NOT yet done).
- Post-hoc: temperature-scaled cross-architecture ensemble with Phase-7
  encoder preds (auto-discovered, aligned by utterance_id), per-dataset
  error diagnostics (happy→excited, frustrated→angry, fear/disgust recall).
- LoRA r=16/α=32 all projections; cosine lr=1.5e-4; paged_adamw_8bit or
  fused AdamW; left-padded inference (RoPE-exact).

### Phase-8 baseline results (single seed 42, 2026-12-16 A100 run)

| dataset | acc | wF1 | macroF1 | val wF1 | train |
|---|---|---|---|---|---|
| MELD test | 0.6609 | **0.6650** | **0.5209** | 0.6795 (best ep1, early-stop ep3) | 42 min |
| IEMOCAP test (S5) | 0.6917 | **0.6912** | **0.6816** | 0.5996 (best ep3) | 33 min |

vs references: MELD InstructERC-LLaMA2-7B 0.6915 · ours P6 ensemble
0.6589 · IEMOCAP InstructERC 0.7139 · ours P1 baseline 0.5515.

- **Contamination control (executed)**: MELD test wF1 named 0.6650 vs
  anonymized 0.6679 (Δ = −0.003) — the model does NOT rely on real
  character names. One control, not a full contamination analysis.
- **macroF1 jumps**: MELD 0.5209 (vs 0.4990 P6 ensemble) and IEMOCAP
  0.6816 are the best macro scores of the project — yet rare-class
  recall still collapses (MELD fear 32.0%, disgust 14.7%).
- **KEY SCIENTIFIC OBSERVATION**: the 7B LLM reproduces the EXACT error
  structure of the encoders — MELD non-neutral→neutral collapse
  (12.6%), fear/disgust near-zero recall; IEMOCAP happy↔excited (25.2%/
  18.4%) and frustrated↔angry (16.8%/16.5%) symmetric confusions.
  Identical error signatures across architectures ~20× apart in size is
  strong evidence the residual errors are DATA-INTRINSIC (label overlap/
  noise), not capacity- or architecture-limited. Supports the
  redundancy thesis.
- **Honest caveats**: (a) IEMOCAP val (S4, 0.5996) vs test (S5, 0.6912)
  is a 9-point inversion — S4 is a harder/different distribution than
  S5; model selection is still sound but the gap must be reported.
  (b) ~2.5 pts below InstructERC on both datasets — but they use
  multi-task auxiliaries + retrieval + non-identical protocols.
  (c) IEMOCAP ep4 train loss collapsed to 0.0105 (near-memorization) —
  LLM arm overfits fast on the smaller train set; motivates 8b.
- Non-fatal `expandable_segments` allocator warnings on IEMOCAP were
  fragmentation under variable-length batches surfacing at epoch-end
  validation (no leak — verified); fixed in ec8714f via pre-validation
  empty_cache.

### Phase 8b — IN FLIGHT preparation (implemented in ec8714f)

`P8_RDROP=1`: R-Drop symmetric-KL consistency regularization on
answer-token distributions (two forwards; memory-safe answer-position
selection frees the (B,L,V) logits immediately). `P8_CW=invsqrt`:
per-example class-weighted CE, weighted-mean normalized. Hypothesis:
both attack the observed overfitting + rare-class collapse directly;
transplants validated on encoders (R-Drop) and DiGemo campaign
(invsqrt, +2.12 macroF1 5-seed replicated). Run naming now variant-aware
(qwen25_7b_rd_cw) — hardcoded naming would have silently skipped any
second run.

## External landscape analysis (for paper framing)

**Text-only MELD wF1** (protocols vary — caveat required):
VowelPrompt LLaMA-4-Scout-17B **70.12** · InstructERC LLaMA2-7B **69.15**
· InstructERC LLaMA-3-8B 67.25 · discriminative cluster ~66.3–67.4
(Skier/DualGATs/MPLP) · EmoBERTa-large 5-seed **65.61** · ours P6 ens
**0.6589**. → We are at EmoBERTa parity, ~1pt below discriminative SOTA,
~3pts below 7B-LLM SOTA. Phase 8 is the run that decides whether we cross.

**AMB-DSGDN (ESWA 2026) text-branch ablation**: their T-only = frozen
utterance-level RoBERTa features + intra/inter-speaker subgraphs +
differential GCN → MELD wa-F1 **65.78**, full multimodal 66.18. Our
serialized-attention text-only 0.6589 ≈ their graph-based text-only and
within 0.3 of their FULL multimodal — direct evidence that explicit
speaker-graph machinery is redundant given contextualized attention.
IEMOCAP caveat: multimodal adds +7 there (acted audio/visual carry
signal); claim must stay scoped to text-only ERC.

**Differentiation strategy (agreed direction)**: the contribution is NOT
"swap LLaMA→Qwen" — it is (a) the systematic negative-results analysis
(CRF/layer-depth/VAD/transition structure all redundant under attention),
(b) contamination-controlled evaluation (speaker anonymization — rare in
ERC), (c) the simple recipe reaching LLM-class numbers, (d) cheap
inference-only diagnostics (context-sensitivity, speaker-ablation) as
measurements rather than assertions. Phase 8b = Qwen + R-Drop + invsqrt
class-balanced CE + LoRA-r64 + 6 epochs (IMPLEMENTED in ec8714f/3d6f4de,
IN FLIGHT on A100 as `qwen25_7b_rd_cw_r64` — see fleet status below).

## Phase 7 — clean-large 3-seed campaign COMPLETE (2026-12-16)

Seeds 42/100/2024, both datasets, L4, memory-aware config (bs8x4, no
ckpt). Full artifacts in Drive mirror incl. per-run meta jsons. Total
wall time ~2.25 h for 3 seeds x 2 datasets.

### MELD test (mean ± std, n=3 seeds)

| metric | mean ± std | seed42 | s100 | s2024 |
|---|---|---|---|---|
| wF1 | **0.6597 ± 0.0042** | 0.6559 | 0.6642 | 0.6589 |
| macroF1 | **0.5058 ± 0.0085** | 0.4965 | 0.5131 | 0.5078 |
| acc | 0.6634 ± 0.0014 | 0.6621 | 0.6648 | 0.6632 |

val wF1 0.6929–0.6966 across seeds (val-selected best epochs 4–6;
early stopping triggered or epoch cap with val still high — mild
undertraining signal, not pursued for consistency).

### IEMOCAP test — session-disjoint S1-3/S4/S5 (mean ± std, n=3 seeds)

| metric | mean ± std | seed42 | s100 | s2024 |
|---|---|---|---|---|
| wF1 | **0.6810 ± 0.0022** | 0.6831 | 0.6788 | 0.6810 |
| macroF1 | **0.6601 ± 0.0038** | 0.6620 | 0.6558 | 0.6626 |
| acc | 0.6831 ± 0.0027 | 0.6862 | 0.6813 | 0.6819 |

### Interpretation

- **Confound-removal thesis CONFIRMED**: the clean single model
  (0.6597) matches the Phase-6 ensemble (0.6589) on MELD — stripping
  WLP+delta cost nothing, and a single model now does what needed an
  ensemble. Advisor's prediction correct.
- **MELD vs external**: above EmoBERTa-large 5-seed (0.6561) and
  AMB-DSGDN text-branch-with-graphs (0.6578); slightly below the
  discriminative cluster (~0.663–0.674) and the Qwen-7B baseline
  (0.6650, single seed — no error bar).
- **IEMOCAP corrected-protocol numbers are strong**: 0.6810 ± 0.0022,
  far above the old leaky Phase-5 reference (0.6666, non-comparable
  protocol) and essentially at AMB-DSGDN text-only parity (0.6863,
  different protocol — caveat). Below InstructERC (0.7139) and the
  Qwen baseline (0.6912).
- **Seed variance is SMALL** (±0.2–0.4 wF1 pts) — the recipe is
  stable; mean±std publication requirement satisfied.
- **Val-test inversion on IEMOCAP confirmed across seeds** (val
  0.60–0.62 vs test 0.68): S4 is intrinsically harder than S5 —
  must be reported; model selection unaffected.
- MELD val (~0.69) vs test (~0.66) goes the other way — known MELD
  distribution shift; report both.
- Post-hoc temperature+prior calibration adds ~+0.3–0.5 macroF1 on
  both datasets (adj rows in per-dataset summaries).

## Phase-8b differentiation arm COMPLETE (2026-12-16, single seed)

Max arm: Qwen2.5-7B + R-Drop (alpha=1.0) + invsqrt class-weighted CE +
LoRA r64/a128 + 6 epochs. Hypothesis was that stronger regularization
+ rare-class weighting + more adapter capacity would differentiate the
LLM from the encoders. Run name `qwen25_7b_rd_cw_r64`.

### Headline numbers (test)

| dataset | metric | 8b max arm | 8a baseline | delta |
|---|---|---|---|---|
| MELD | wF1 | **0.6681** | 0.6650 | +0.003 |
| MELD | acc | **0.6739** | 0.6609 | +0.013 |
| MELD | macroF1 | 0.5109 | 0.5209 | −0.010 |
| IEMOCAP | wF1 | 0.6901 | 0.6912 | −0.001 |
| IEMOCAP | acc | 0.6893 | 0.6917 | −0.002 |
| IEMOCAP | macroF1 | 0.6775 | 0.6816 | −0.004 |

**Verdict: the differentiation arm is a null result.** wF1 moves +0.003
on MELD and −0.001 on IEMOCAP — inside seed noise in both directions.
Regularization, class weighting, and 4x adapter capacity buy nothing.
Consistent with the data-intrinsic ceiling thesis.

### Cross-architecture ensembles (val-selected blend weight) — best numbers in project

| dataset | ensemble | wF1 | acc | macroF1 |
|---|---|---|---|---|
| MELD | qwen8b + enc_s100 @0.40 | **0.6708** | 0.6728 | 0.5134 |
| IEMOCAP | qwen8b + enc_s100 @0.55 | **0.7023** | 0.7022 | 0.6855 |

Error complementarity (why ensembling works), test sets:
- MELD: both-correct=1518 qwen-only=241 enc-only=210 neither=641 —
  near-symmetric; oracle union = 75.4% acc
- IEMOCAP: both-correct=967 qwen-only=151 enc-only=146 neither=358 —
  near-symmetric; oracle union = 77.9% acc

Yet even the oracle ceiling of errors is bounded, and the ensemble
gain over best-single is +0.003 (MELD) / +0.012 (IEMOCAP) at 20x
compute — the ceiling barely moves. Honest framing: complementary
errors exist but exploiting them buys ~1 point at most.

### Three hard-won scientific observations

1. **Fear recall is 6% (3/50) even WITH 1.66x class weighting** — the
   strongest evidence yet that fear/disgust collapse is not a loss-
   weighting problem: the classes are intrinsically unlearnable from
   text (or their labels are noise). A negative result that kills an
   obvious reviewer suggestion before it arrives.
2. **R-Drop does not prevent memorization in LLM fine-tuning**:
   IEMOCAP train loss hit 0.0137 by ep5 despite alpha=1.0; val peaked
   ep3 (0.6128) then declined. Early stopping caught the peak.
3. **Contamination control replicates**: named vs anonymized speakers
   delta +0.0057 — small; the 7B model is not exploiting Friends
   character names (consistent with baseline delta -0.003).

### Reference points (published, their protocols)

InstructERC-llama2-7B reports wF1 0.6915 (MELD) / 0.7139 (IEMOCAP) —
single numbers, own protocol; see external-SOTA section for the
comparability caveats. Our IEMOCAP ensemble (0.7023) approaches their
7B number with a fraction of their pipeline complexity.

## Variant arms 7c/7d/combo COMPLETE — both datasets (2026-12-16, all seed 42)

Tests of layer-diversity (7c: 4-layer CLS concat) and class weighting
(7d: invsqrt CE), plus their combination. All comparisons are SAME-SEED
(seed 42) against clean-large, which reduces but does not eliminate
noise — replication required before publication claims.

### MELD test wF1 (clean seed-42 reference: 0.6559; 3-seed mean 0.6597)

| arm | acc | wF1 | macroF1 | delta vs clean mean |
|---|---|---|---|---|
| 7c layer-concat | 0.6590 | 0.6580 | 0.5090 | -0.002 |
| 7d invsqrt CW | 0.6648 | 0.6657 | 0.5166 | +0.006 |
| **combo lc+cw** | **0.6736** | **0.6753** | **0.5260** | **+0.016** |

**combo is the best single-model MELD result in the project** — ahead
of the 7B 8b max arm (0.6681) and even the cross-architecture ensemble
(0.6708), at 355M params and minutes of training. +0.016 over the clean
mean is ~4x the seed std — but it is one seed and the best of several
arms (multiple-comparison inflation possible). REPLICATION ACROSS 3
SEEDS IS NOW THE TOP-PRIORITY EXPERIMENT.

### IEMOCAP test wF1 (clean 3-seed mean: 0.6810)

| arm | acc | wF1 | macroF1 | delta vs clean mean |
|---|---|---|---|---|
| 7c layer-concat | 0.6850 | 0.6863 | 0.6727 | +0.005 |
| 7d invsqrt CW | 0.6652 | 0.6664 | 0.6529 | -0.015 |
| combo lc+cw | 0.6776 | 0.6791 | 0.6673 | -0.002 |

### The interaction is dataset-dependent — consistent with the unifying story

- Class weighting HELPS MELD (+0.006 alone, synergy in combo) — MELD
  has extreme imbalance and rare-class collapse; reweighting rescues
  macroF1 (0.5166/0.5260 vs 0.5058 clean).
- Class weighting HURTS IEMOCAP badly (-0.015) — classes are roughly
  balanced there; distorting the loss inflates happy/excited confusion.
  And note Qwen-8b on IEMOCAP showed the same null/negative pattern.
- Layer-concat is the reverse: no effect on MELD, small gain on
  IEMOCAP (+0.005) — consistent with Phase-9: IEMOCAP profits from
  richer contextual representation (layer diversity), MELD does not
  need it. The Phase-4 null ('layer choice does not matter') is thus
  refined, not overturned: layer diversity matters only where
  contextual inference is the bottleneck, and even there only mildly.
- Combo on IEMOCAP: the two effects roughly cancel (+0.005 -0.015 ~=
  -0.002 net) — near-additive interference.

### Provenance note — unintentional verbalizer replication

The verbalizer IEMOCAP artifacts in Drive are the L4 retrain, NOT the
T4 original: the recovery pass started before the T4 leg finished
mirroring (race condition), found no artifacts, and validly retrained
same-seed same-config. The overwrite is harmless scientifically — it
is an unintentional fixed-seed replication measuring pure run-to-run
nondeterminism: T4 test wF1 0.6792 vs L4 0.6768 (delta 0.0024, same
seed!). Useful reproducibility evidence: even at fixed seed, hardware/
nondeterminism noise is ~±0.002-3 on IEMOCAP. Val trajectories
differed more (T4 peaked ep2 0.6031; L4 ep5 0.6170) — checkpoint
selection is the dominant noise source. Drive version history retains
the T4 files for ~30 days if ever needed.

## MLM-verbalizer head — MELD COMPLETE (2026-12-16, single seed 42)

First test of the hypothesis that ERC should use the pretrained MLM
head (the model's native output layer) instead of a randomly
initialized classifier: roberta-large as a masked-LM verbalizer,
emotion predicted from the distribution over class-name tokens at a
<mask> position. Same data, same context assembly, same training
recipe as clean-large.

### MELD test

| model | acc | wF1 | macroF1 |
|---|---|---|---|
| **verbalizer_large** | **0.6674** | **0.6653** | 0.5098 |
| clean-large 3-seed mean | 0.6634±.0014 | 0.6597±.0042 | 0.5058±.0085 |
| Phase-6 ensemble | 0.6632 | 0.6589 | 0.4990 |
| Qwen2.5-7B LoRA baseline | 0.6609 | 0.6650 | **0.5209** |
| verbalizer+adj_wf1 (posthoc, val-tuned T/tau) | 0.6640 | 0.6677 | 0.5226 |

- Single-seed (42) result, artifacts in the standard mirror layout.
  Seed replication REQUIRED before publication claims — treat as an
  existence proof, not a mean.
- **The 355M encoder with its native MLM head matches/exceeds the 7B
  LLM on wF1 and accuracy** — strongest evidence yet for the project's
  central claim: capacity is not the bottleneck in text-only ERC.
  Qwen retains a macroF1 edge (0.521 vs 0.510) — honest reporting.
- Training dynamics support the pretraining-reuse hypothesis: epoch-1
  val wF1 0.6563 vs clean head's 0.6041-0.6303 — the verbalizer starts
  from a much better place because the output layer is already
  calibrated by MLM pretraining.
- Val-test note: verbalizer val_wF1 (0.6745) is LOWER than clean-large
  (0.69+) yet test is higher — another instance of MELD val/test split
  instability; reinforces the need for multi-seed evaluation.
- IEMOCAP leg COMPLETE (same seed, artifacts mirrored).

### IEMOCAP test

| model | acc | wF1 | macroF1 |
|---|---|---|---|
| verbalizer_large | 0.6825 | 0.6792 | 0.6545 |
| clean-large 3-seed mean | 0.6831±.0027 | **0.6810±.0022** | 0.6601±.0038 |
| Qwen2.5-7B 8b max arm | 0.6893 | 0.6901 | 0.6775 |
| best cross-arch ensemble | 0.7022 | 0.7023 | 0.6855 |

### The MELD/IEMOCAP asymmetry — the verbalizer helps only where context does NOT matter

Verbalizer vs clean-head delta: MELD +0.0056 wF1 (0.6653 vs 0.6597
mean — and matches the 7B), IEMOCAP -0.0018 wF1 (0.6792 vs 0.6810 —
inside noise, i.e. no gain). Combined with the Phase-9 dissociation a
coherent mechanism emerges: MLM pretraining loads token-level
representations with utterance-level semantics, and reusing the
pretrained head pays off exactly where the task is utterance-level
(MELD: noctx cost only 1.3pts). Where the bottleneck is contextual
inference over emotional trajectories (IEMOCAP: noctx cost 24pts),
the head is irrelevant because the limiting factor is not output
calibration but cross-utterance reasoning — which no head choice
provides. Refined paper claim: the pretrained head matters where the
task is semantic classification; context-heavy ERC is bottlenecked
elsewhere, and neither capacity (7B null) nor head choice
(verbalizer null on IEMOCAP) moves it.
Training-dynamics note: IEMOCAP verbalizer val peaked ep2 (0.6031)
then declined hard (0.5725 by ep4) — fastest overfitting of any arm;
consistent with small-train-set memorization. MELD val instead climbed
through ep6.

## Phase 9 — context diagnostics COMPLETE (2026-12-16, seed-42 ckpts)

Inference-only probes: test inputs rebuilt with controlled corruptions,
measuring how the trained clean-large model actually uses dialogue
context. Control anchors reproduce training-time test numbers exactly
(0.6559 / 0.6831) — reconstruction validated.

### MELD test — wF1 by condition (delta vs control)

| condition | wF1 | macroF1 | delta |
|---|---|---|---|
| control (k4/2) | 0.6559 | 0.4965 | — |
| noctx (target only) | 0.6428 | 0.4829 | **−0.013** |
| pastonly (k4/0) | 0.6561 | 0.5043 | +0.000 |
| futureonly (0/2) | 0.6490 | 0.4838 | −0.007 |
| reduced_k2 | 0.6609 | 0.5039 | +0.005 |
| shuffled_past | 0.6553 | 0.4857 | −0.001 |
| wrong_dialogue | 0.6262 | 0.4533 | **−0.030** |

### IEMOCAP test — wF1 by condition (delta vs control)

| condition | wF1 | macroF1 | delta |
|---|---|---|---|
| control (k4/2) | 0.6831 | 0.6620 | — |
| noctx (target only) | 0.4409 | 0.4134 | **−0.242** |
| pastonly (k4/0) | 0.6650 | 0.6425 | −0.018 |
| futureonly (0/2) | 0.5996 | 0.5780 | −0.084 |
| reduced_k2 | 0.6443 | 0.6232 | −0.039 |
| shuffled_past | 0.6704 | 0.6455 | −0.013 |
| wrong_dialogue | 0.3430 | 0.3129 | **−0.340** |

### Interpretation — a dataset dissociation nobody has measured before

- **IEMOCAP: deep semantic context use.** Removing context costs 24
  points; FOREIGN context costs 34 — actively worse than no context at
  all, proof the model reads and is misled by semantic content.
  Utterances are short/fragmentary ('Excuse me.') and truly
  context-dependent. Past carries most value (−0.018) but future also
  informative (−0.084 when alone).
- **MELD: shallow but real context use.** No-context costs only 1.3
  points — MELD is essentially an utterance-level task with marginal
  context benefit (utterances are long, self-contained sitcom lines).
  Yet wrong-dialogue costs 3 points — the model DOES read context
  semantically; correct context just adds little. Shuffling costs
  nothing: context is treated as an unordered bag, not a sequence.
- **Deployment-relevant**: pastonly ≈ control on MELD (+0.000) and
  −0.018 on IEMOCAP — future turns are dispensable on MELD, mildly
  valuable on IEMOCAP. Since future context is unavailable at real
  deployment, this is the honest operating point.
- **Why this matters for the literature**: context-modeling papers
  report bigger gains on IEMOCAP than MELD without explaining why —
  these probes provide the first direct measurement: the datasets
  differ in context-dependence by an order of magnitude, and a single
  attention architecture adapts its context usage to dataset needs
  WITHOUT any structural priors. Strengthens the redundancy thesis:
  the architecture learns the right amount of context use per dataset.
- Caveat: single-checkpoint (seed 42) diagnostics; replicate on one
  more seed before the paper. Probes novel to ERC literature — no
  published wrong-dialogue control exists to our knowledge.

## Current experiment fleet status (2026-12-16, updated while runs in flight)

| instance | job | run names / artifacts | status |
|---|---|---|---|
| L4 #1 | clean-large 3-seed campaign | `final_three_seed_run_clean_large[_s100/_s2024]` | **COMPLETE** — MELD 0.6597±.0042 / IEMOCAP 0.6810±.0022 |
| A100 | Phase-8b max arm | `qwen25_7b_rd_cw_r64` | **COMPLETE** — null differentiation result; ensembles 0.6708/0.7023 |
| L4 #1 | Phase-9 context diagnostics | `phase9_diagnostics_*` | **COMPLETE** — MELD shallow / IEMOCAP deep dissociation |
| T4+L4 | verbalizer head | `verbalizer_large` | **COMPLETE** — MELD 0.6653 (matches 7B) / IEMOCAP 0.677-0.679 (parity); unintended replication measured |
| L4 #2 | variant arms 7c/7d/combo | `clean_large_lc` / `clean_large_cw` / `clean_large_lc_cw` | **COMPLETE** both datasets — combo MELD 0.6753 = best single model in project; replication is top priority |

**All launched experiments are now COMPLETE.** Remaining GPU work is replication-only (by priority): (1) combo lc+cw 3-seed both datasets; (2) verbalizer 3-seed MELD; (3) Phase-9 probes on a second seed; (4) optional Qwen+mean-of-3-seeds ensemble posthoc (no GPU needed).

## Audit note — Phase-8 label first-token map (verified 2026-12-16, local tokenizer)

External-LLM audit flagged that Qwen label first-tokens are BPE
fragments ('f','dis','sur','ang','exc','fr') rather than semantic
words. Verified against Qwen2.5-7B-Instruct tokenizer locally:

- NOT a correctness bug: training answers and inference candidates
  use identical tokenization (bare label -> first token id), so the
  classifier reads exactly what SFT trained it to emit.
- Structural cause: chat template ends 'assistant
' (newline, no
  space) -> BPE cannot merge the leading-space form; fragments are
  forced by prompt format, not a coding error.
- Every label HAS a single-token semantic form with leading space
  (' fear'->8679, ' disgust'->67062, ' sadness'->50878, ' surprise'->
  12761, ' angry'->18514, ' excited'->12035, ' frustrated'->32530,
  ' sad'->12421, ' anger'->19234, ' joy'->15888, ' neutral'->20628,
  ' happy'->6247). Fix = answer=' '+label; zero-cost Phase-8c ablation
  if ever wanted.
- Plausible-but-unproven efficiency concern: fragment first-tokens
  carry weaker pretrained emotion semantics, possibly hurting rare
  classes. Counter-evidence: encoder collapses on same classes; 8b
  fear recall got WORSE (6%) than 8a (32%) under class weighting —
  points to optimization dynamics, not tokenization.
- Disposition: document as future-work ablation arm; published
  numbers stand (self-consistent train/inference tokenization).

## Operational incidents log (for KT — every failure encountered and its fix)

1. **mkdir bug (fixed 1788fb5)**: per-dataset output subdirs
   (`phase7/meld`, `phase7/iemocap`) never created → `torch.save` crashed
   AFTER 90 min of training; nothing persisted. Lesson: create save-path
   dirs at run start, not at save time. Live-instance rescue: manual
   New Folder in Colab Files panel works mid-run (files panel is
   independent of cell execution).
2. **GitHub raw CDN staleness**: `raw.githubusercontent.com/main/...`
   serves cached copies for minutes after a push; query-param cache
   busters unreliable (some nodes strip them). Mitigation: pin the full
   commit hash in the wget URL — immutable, never cached, audit-grade
   provenance. Pre-flight in instance: `python -m py_compile` the
   downloaded file + grep for a feature string unique to the fix.
3. **meta-json NameError (fixed 1e1cad8)**: referenced nonexistent
   globals `P7_SEED`/`P7_LAYER_CONCAT` (actual: `SEED`/`P7_LC`) — would
   have crashed AT THE SAVE STEP after full training. Caught pre-launch
   by an AST scan for undefined globals. Lesson: after any edit touching
   save paths, grep-verify every referenced global exists.
4. **cp1252 encoding corruption (fixed 099c2d8)**: Windows Python
   `open(...,'w')` defaults to locale encoding (cp1252) — an em dash in
   an inserted comment became raw byte 0x97, invalid UTF-8 → SyntaxError
   in the downloaded file. Local py_compile passed (!) because the byte
   was valid in the local read path. Lesson: compile-check THE
   DOWNLOADED FILE in the target instance; byte-scan repo files after
   Windows-side scripted edits.
5. **cw_vec device mismatch (fixed ef8e49c)**: class-weight tensor
   created on CPU, indexed by CUDA tensor — crashed 15s into launch
   (fast-fail, no cost). Lesson: device-placement bugs hide from CPU-only
   simulations; check .to(DEVICE) chains explicitly.
6. **Hardcoded run-name silent-skip trap (fixed ec8714f)**: phase8 run
   name was literally 'qwen25_7b' — a second run would have found
   artifacts existing and SILENTLY SKIPPED all training. Now
   variant-aware run names + optional P8_PREFIX/P7_PREFIX namespaces.
7. **Allocator fragmentation (mitigated ec8714f)**: non-fatal
   `expandable_segments` OOM-mapping warnings growing across epochs —
   NOT a leak (audited: loss.item(), no_grad eval, .cpu() transfers all
   correct); fragmentation from variable-length batches surfacing at
   epoch-end validation. Mitigation: torch.cuda.empty_cache() before
   each validation.
8. **LLRD embeddings lookup bug (fixed 09b6b1c)**: verbalizer's
   AutoModelForMaskedLM nests embeddings at enc.roberta.embeddings —
   direct getattr missed them, training embeddings at full lr instead of
   layer-decayed rate (3.4x hot). Caught in pre-launch audit. Lesson:
   the verbalizer path had NEVER completed a run — unexercised paths
   deserve line-by-line audit before first launch, exactly the audit
   that caught incidents 3/8.

## Infrastructure knowledge (for KT)

- **Memory-aware phase7 config**: auto-detects VRAM — >=20GB (L4/A100):
  bs8 x accum4, no grad checkpointing (~5 min/epoch MELD); T4: bs4 x
  accum8 + checkpointing (~14 min/epoch). Effective batch 32 BOTH ways —
  cross-hardware results comparable. P7_CKPT=1 forces conservative mode.
  Measured: 14min -> 4.9min/epoch on L4.
- **Artifact system**: deterministic run names (seed/variant/prefix
  suffixes), artifacts written atomically at completion (ckpt+preds+
  meta json together — partial writes impossible by construction);
  mirror to Drive after each write; restore-from-mirror at startup;
  skip-if-artifacts-exist. meta_*.json carries provenance: seed, flags,
  val curve, best epoch, GPU, UTC finish.
- **IEMOCAP tar resolution order**: local candidates -> Drive
  auto-detect (incl. PhD_Source/Database/iemocap_text_audio.tar.gz) ->
  P7_IEMO_URL/P8_IEMO_URL plain-GET (R2 public URL works, fast, no
  gdown throttle) -> P7_IEMO_LINK gdown fallback chain. Download once
  per instance, reused across sequential arms.
- **Multi-account consolidation**: share p7/p8_artifacts folder
  main->second account with edit access + 'Add shortcut to MyDrive' —
  mirror path resolves cross-account, artifacts consolidate.
- **Colab drive mirror is write-behind-safe**: mirror writes are small
  and end-of-run only; training never blocks on Drive I/O.
