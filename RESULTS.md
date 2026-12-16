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

## Phase 4 — Layer-Wise Depth Analysis (IN PROGRESS)

Frozen every-3-layer probes (LR+MLP) on roberta-base/large + fine-tuning
comparison (final_layer vs truncated_mid_upper vs weighted_layer_pooling)
on both datasets. Crash-safe Drive mirror at `MyDrive/p4_artifacts/`.
Results pending — see `outputs/layer_analysis/`.
