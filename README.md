# VAD_16Dec

Text-only emotion-recognition research pipeline on IEMOCAP + MELD:

- **Phase 1** (`phase1_roberta.py`) — roberta-base fine-tune with shared MLP head,
  produces test/val prediction CSVs + metrics for both datasets.
- **Phase 2** (`phase2_vad.py`) — contextual affective surprisal: word-by-word
  RoBERTa MLM masking -> NRC-VAD deviation -> error/emotion probes + late fusion.
- **Phase 3** (`phase3_multitask_vad.py`) — multi-task VAD regression head
  (CE + lambda*MSE on lexicon-mean VAD), lambda grid, per-class recall on
  confusion pairs.
- **Phase 4** (`phase4_layerwise.py`) — layer-wise depth analysis: frozen
  every-3-layer probes (LR+MLP) on roberta-base/large, then fine-tuning
  comparison of final_layer vs truncated_mid_upper vs weighted_layer_pooling,
  plus ensembles. Crash-safe: every artifact is mirrored to Google Drive
  (`P4_MIRROR`, default `/content/drive/MyDrive/p4_artifacts`) as it is written
  and restored on startup.

## Layout
- `phase1_roberta.py` — Phase 1 benchmark (roberta-base only)
- `phase2_vad.py` — Phase 2 VAD-deviation pipeline
- `phase3_multitask_vad.py` — Phase 3 multi-task VAD injection
- `phase4_layerwise.py` — Phase 4 layer-wise analysis (self-contained)
- `lexicon/unigrams-NRC-VAD-Lexicon-v2.1.txt` — NRC-VAD v2.1 unigrams (44,728 terms)
- `sample.txt` — connectivity test file

## Run in Colab (fresh instance, end-to-end)
```bash
git clone --depth 1 https://github.com/sgimayank/VAD_16Dec.git /content/VAD_16Dec
python /content/VAD_16Dec/phase1_roberta.py   # ~1-2 h (downloads IEMOCAP tar + trains)
python /content/VAD_16Dec/phase2_vad.py       # ~30-60 min (MLM sweep + probes + fusion)
python /content/VAD_16Dec/phase3_multitask_vad.py  # ~30 min (VAD multi-task lambda grid)
python /content/VAD_16Dec/phase4_layerwise.py      # ~3-5 h (layer-wise; mount Drive first)
```

Phase 4 knobs (env vars): `P4_MODE=part1|part2|part3|all`,
`P4_MODELS=base,large`, `P4_DATASETS=iemocap,meld`,
`P4_OUT=/content/outputs`, `P4_MIRROR=/content/drive/MyDrive/p4_artifacts`.

Phase 1 writes `/content/outputs/<ds>/{preds_roberta.csv, preds_roberta_val.csv,
cross_model_analysis.csv, ...}` which Phase 2 auto-detects. To skip Phase 1 on a
later run, the artifacts can also live in `artifacts/<ds>/` inside the repo.

### IEMOCAP tar acquisition (automatic, in order)
1. `/content/iemocap_text_audio.tar.gz` or `/content/iemocap_audio.tar.gz` if present
2. Mounted Google Drive: `MyDrive/DatabaseSource/` or `MyDrive/PhD_Source/Database/`
3. `gdown` public file IDs (3 fallbacks)
4. Cloudflare R2 `ai-ml-files-1/iemocap_audio.tar.gz` — only if `R2_ACCESS_KEY` +
   `R2_SECRET_KEY` env vars are set

Only `Session*/dialog/**/*.txt` members are extracted (~transcripts); the 3.1 GB
tar is still downloaded whole.

NRC-VAD is non-commercial research/educational use only.
