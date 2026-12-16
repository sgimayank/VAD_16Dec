# Win_VAD_16Dec — Emotion Recognition in Conversation (ERC)

Text-only ERC on **IEMOCAP** (6-class) and **MELD** (7-class) using
RoBERTa-family encoders plus a Qwen2.5-7B causal-LLM arm. Experiments run
on Colab T4/L4/A100; code lives in this repo, artifacts are mirrored to
Google Drive and archived locally under `win_victory/`.

---

## The Win

**Headline: Phase 5 — speaker-aware dialogue context + target-span
pooling** lifts test wF1 from the Phase-1 single-utterance baseline:

| Dataset | Phase-1 baseline | Phase-5 best (Run B `past_future`) | Phase-6 best (MELD only) | Δ wF1 |
|---|---|---|---|---|
| IEMOCAP | 0.5515 | **0.6666** | — (pending tar/session-split fix) | +0.115 |
| MELD | 0.6297 | 0.6414 | **0.6589** (R1+R4 ensemble) | **+0.029** |

Phase-6 MELD detail: roberta-large + R-Drop + WLP/delta arch = best
single (0.6570 wF1, 0.5015 macroF1); R1(base)+R4 prob ensemble +
logit-adjust = 0.6589 wF1 / ~0.50 macroF1. The proposed WLP+delta
architecture *underperformed* plain CE on base — consistent with the
Phase-4 layer-mix null; the gains come from scale + consistency +
ensembling.

Full Phase-5 ladder (test wF1): IEMOCAP A=0.650 → B=0.667 → C(EACL)=0.649
→ D(CRF)=0.655; MELD A=0.636 → B=0.641 → C=0.635 → D=0.635.

**Honest caveats:** EACL gave the best *val* wF1 on IEMOCAP (0.726) but
worse *test* — it overfits the same-session val split. The dialogue CRF
is a clean null (transition matrix ≈ uniform, inertia ≈ random on both
datasets). The gain comes from context + target-span pooling alone.
Single seed; full tables in `RESULTS.md`.

Phase 4 layer-wise analysis **complete — null result**: frozen probes
favored mid layers, but fine-tuning shows no consistent depth advantage
(final_layer wins on large + MELD; WLP weights ≈ uniform). See
`RESULTS.md`.

### Phase 6 — Context ERC v2 + scaling (MELD complete)
`phase6_context_erc.py` — adds multi-layer WLP token mixing,
relative-speaker delta pooling `[h_t, h_t−h_self, h_t−h_other]`, R-Drop
consistency loss, roberta-large scaling, and post-hoc ensemble +
temperature/logit-prior adjustment. Drive-free (fresh instance safe).
IEMOCAP path pending transcript tar + session-disjoint val fix.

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

### Phase 6 — Context ERC v2 (WLP + delta + R-Drop + scaling)
`phase6_context_erc.py` — MELD complete; IEMOCAP pending. See
`RESULTS.md` for the table and verdict (scale+R-Drop+ensemble win;
WLP+delta hurt on base).

### Phase 7 — Clean context ERC + MLM verbalizer (in flight)
`phase7_erc.py` — drops the WLP+delta head (confound flagged by advisor:
it lost −0.013 wF1 on base). Two heads behind `P7_HEAD`:

- `clean`: cls+target span pooling → MLP head with **multi-sample
  dropout** (5 branches); R-Drop α=1.0.
- `verbalizer`: cloze suffix `Overall, {speaker} feels <mask>.` →
  pretrained `lm_head` logits averaged over single-token verbalizer sets.
  Phase-4-motivated: align ERC with MLM-specialized top layers instead
  of bypassing them.

IEMOCAP uses **session-disjoint** Train=S1–3 / Val=S4 / Test=S5 with
`[SELF]`/`[OTHER]` tags (fixes Phase-5 val leakage). `P7_SEED` enables
parallel multi-seed runs (non-42 seeds get `_s<N>` filename suffixes).

### Phase 8 — 7B causal LLM ERC (baseline complete, 8b in flight, A100)
`phase8_llm_erc.py` — Qwen2.5-7B-Instruct with QLoRA-NF4 or BF16-LoRA
(`USE_4BIT`). Classification-by-verbalizer: single forward pass, first-
token logits over distinct label-token ids — no generation. Completion-
only causal-LM loss. Context parity k=4/k=2; neutral prompts. MELD
speaker-anonymization contamination control (named vs Speaker_N test
inference). Temperature-scaled cross-arch ensemble with Phase-7 preds.
Baseline results in RESULTS.md (MELD 0.6650 / IEMOCAP 0.6912).

**Phase 8b (in flight)**: `P8_RDROP=1` symmetric-KL consistency loss on
answer-token distributions (two forwards; logits tensor freed after
answer-position selection so memory stays flat) + `P8_CW=invsqrt`
per-example class-weighted CE expanded to answer positions,
weighted-mean normalized + `P8_LORA_R=64` capacity + `P8_EPOCHS=6`.
Run naming is variant-aware (`qwen25_7b_rd_cw_r64`); `empty_cache`
before each validation kills cross-epoch allocator fragmentation.

---

## Reproduce

```
Colab T4 → clone repo → mount Drive → python phase<N>_<name>.py
```

Per-script env knobs: `P5_DATASETS`, `P5_RUNS`, `P5_DEBERTA`,
`P4_MODELS`, `P4_MODE`;
`P7_HEAD`/`P7_SEED`/`P7_DATASETS`/`P7_LAYER_CONCAT`/`P7_CW`/
`P7_PREFIX`/`P7_CKPT`/`P7_IEMO_URL`/`P7_IEMO_LINK`;
`P8_DATASETS`/`USE_4BIT`/`P8_RDROP`/`P8_RDROP_ALPHA`/`P8_CW`/
`P8_LORA_R`/`P8_LORA_ALPHA`/`P8_EPOCHS`/`P8_BS`/`P8_ACCUM`/`P8_PREFIX`.
Artifacts → `/content/outputs/...` with live mirror to
`MyDrive/p<N>_artifacts/`; crash → new instance, mount Drive, re-run —
skip-if-done resumes.

**Launch ritual (hard-won, see incidents log in RESULTS.md)**: pin the
full commit hash in the wget URL (raw.githubusercontent CDN caches
`main` for minutes); pre-flight `python -m py_compile` the downloaded
file in the instance + grep for a fix-specific string; then run.
