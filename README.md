# VAD_16Dec

Phase 2 pipeline: Contextual Affective Surprisal — word-by-word RoBERTa-base MLM
masking -> NRC-VAD deviation -> error/emotion probes on IEMOCAP + MELD.

## Layout
- `phase2_vad.py` — full pipeline (lexicon -> MLM extraction -> stats -> probes -> fusion)
- `lexicon/` — NRC-VAD-Lexicon v2.1 (unigrams preferred)
- `artifacts/<iemocap|meld>/` — Phase 1 CSVs: preds_roberta.csv, preds_roberta_val.csv,
  cross_model_analysis.csv
- `sample.txt` — connectivity test file

## Run in Colab
```bash
git clone --depth 1 https://github.com/sgimayank/VAD_16Dec.git /content/VAD_16Dec
python /content/VAD_16Dec/phase2_vad.py
```

Outputs land in `/content/outputs/<ds>/vad_analysis/`.

NRC-VAD is non-commercial research/educational use only.
