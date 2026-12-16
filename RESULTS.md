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
measurements rather than assertions. Optional future arm: Phase 8b =
Qwen + R-Drop + class-balanced loss (our regularizers transplanted to
the LLM — currently NOT implemented).
