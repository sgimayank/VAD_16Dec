# Win_VAD_16Dec — Emotion Recognition in Conversation (ERC)

Text-only ERC on **IEMOCAP** (6-class) and **MELD** (7-class) using
RoBERTa-family encoders. All experiments run on Google Colab T4;
code lives in this repo, artifacts are mirrored to Google Drive and
archived locally under `win_victory/`.

---

## The Win

**Headline: Phase 5 — speaker-aware dialogue context + target-span
pooling + emotion-anchored contrastive loss (EACL).**

| Dataset | Phase-1 baseline (test wF1) | Phase-5 best run | Test wF1 | Δ wF1 |
|---|---|---|---|---|
| IEMOCAP | 0.5515 | Run C `past_future`+EACL | _pending_ | _pending_ |
| MELD | 0.6297 | _pending_ | _pending_ | _pending_ |

**Status:** Phase 5 IEMOCAP complete — val wF1 ladder A(past_only)=0.682 →
B(past_future)=0.716 → C(+EACL)=0.726; dialogue BiGRU-CRF = **null result**
(transition matrix ≈ uniform, inertia 0.169 ≈ random). MELD Phase 5
running. Phase 4 layer-wise analysis resumed after a transformers-v5
compatibility fix.

Full numbers: `RESULTS.md` + per-run CSVs under `win_victory/`.

---

## Methodology

Phased ablation program. Every phase: `seed=42`, early stopping on val
wF1, all predictions + confusion matrices persisted. Each phase tests
one hypothesis; negative results are recorded, not hidden.

### Phase 1 — Single-utterance baseline
`phase1_roberta.py` — `roberta-base`, utterance-only, `[CLS]` → MLP →
softmax. IEMOCAP: speaker-independent Session-5 test. MELD: standard
split. **This is the baseline every later phase must beat.**

### Phase 2 — VAD-surprisal analysis
`phase2_vad.py` — MLM-predicted VAD vs NRC-VAD lexicon deviation:
probes + late fusion. **Verdict: negative** — associations significant
but tiny (|rb| ≈ 0.1); fusion degraded every metric.

### Phase 3 — Multi-task VAD injection (lite)
`phase3_multitask_vad.py` — shared encoder + CE head + auxiliary
`Linear(hidden→3)` VAD-regression head; `L = CE + λ·MSE` on
standardized utterance-mean VAD from the lexicon. λ ∈ {0, 0.1, 0.3, 1.0}.
**IEMOCAP: dead. MELD: marginal-acceptable** (λ=0.1 → +0.005 wF1,
+0.032 macroF1, rare-class recall gains on fear/disgust/surprise).

### Phase 4 — Layer-wise depth analysis
`phase4_layerwise.py` — frozen RoBERTa hidden states at every 3rd layer
+ LR/MLP probes; fine-tuning comparison of `final_layer` vs
`truncated_mid_upper` vs `weighted_layer_pooling` on **roberta-base and
roberta-large**, both datasets. Question: do mid/lower layers or learned
layer-mixing beat final-layer fine-tuning (i.e., is emotion signal
washed out by MLM-specialized top layers)?

### Phase 5 — Context ERC (the win)
`phase5_context_erc.py` — strict ablation ladder:

- **Context formats** (`max_length=384`, target never truncated):
  `past_only` (k=5 past turns) vs `past_future` (k=4 past + target +
  k=2 future), speaker-tagged `"{speaker}: {utterance}"`.
- **Target-span pooling**: binary `target_mask` → mean-pool over target
  tokens only, concat `[CLS]` → `Linear(2D→256)→LN→GELU→Dropout→Linear`.
- **Run A/B**: CE loss on each context format.
- **Run C**: + Emotion-Anchored Contrastive Loss — SupCon (τ=0.1,
  w=0.2) pulling samples toward same-class anchors + anchor-repel
  (w=0.1) on most-similar off-diagonal anchor pairs; anchors
  description-initialized.
- **Run D**: frozen best encoder → per-utterance features →
  2-layer bidirectional GRU (hidden=128) + linear-chain CRF over full
  dialogues (emotional inertia / transition modeling).
- Optional: `deberta-v3-base` backbone check (`P5_DEBERTA=1`).

**T4-safe everywhere**: fp16, bs=8 × accum=4, encoder lr=2e-5 /
head lr=1e-4, max 6 epochs, patience=2.

---

## Reproduce

```
Colab T4 → clone repo → mount Drive → python phase<N>_<name>.py
```

Per-script env knobs: `P5_DATASETS`, `P5_RUNS`, `P5_DEBERTA`,
`P4_MODELS`, `P4_MODE`. Artifacts → `/content/outputs/...` with live
mirror to `MyDrive/p<N>_artifacts/`; crash → new instance, mount Drive,
re-run — skip-if-done resumes.
