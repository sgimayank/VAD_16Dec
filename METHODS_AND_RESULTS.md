# Methods and Results — Objective Record

Compact factual record of all experimental configurations and measured
outcomes. No hypotheses, no interpretation. All runs seed=42 unless
suffixed otherwise. Date of record: 2026-12-16.

---

## 1. Data

### 1.1 MELD

| property | value |
|---|---|
| classes | anger, disgust, fear, joy, neutral, sadness, surprise (7) |
| split | official train/dev/test, dialogue-disjoint |
| train/val/test utterances | 9989 / 1109 / 2610 |
| dialogues | 1432 |
| speaker representation | real character names (`Chandler: ...`) |

### 1.2 IEMOCAP

| property | value |
|---|---|
| classes | angry, excited, frustrated, happy, neutral, sad (6); mapped from raw labels neutral/anger/frustration/sadness/happiness/excited |
| split | session-disjoint: train=Ses01–03, val=Ses04, test=Ses05 |
| train/val/test utterances | 4246 / 1512 / 1622 |
| dialogues | 151 transcript files, 100% single-dialogue, file-order |
| speaker representation | relative tags SELF/OTHER (target speaker = SELF) |
| context pools | stage-aware: train inputs draw context from S1–3 only; val from S1–4; test from S5 |

---

## 2. Encoder input construction (Phases 5–7, 9)

```
<BOS> [PAST] spk: utt </s> ... (up to k=4, nearest-first, budget-dropped)
      [TARGET] spk: utt </s>
      [FUTURE] spk: utt </s> ... (up to k=2) <EOS>
```

| parameter | value |
|---|---|
| max_len | 384 subword tokens; target never truncated; past/future turns dropped nearest-last when over budget |
| past_k / fut_k | 4 / 2 |
| masks | binary target/self/other token masks aligned to input |
| speaker format | `{speaker}: {utterance}` per turn; IEMOCAP uses SELF/OTHER by relation to target speaker |

---

## 3. System configurations

### 3.1 Phase 1 — utterance baseline
roberta-base; single utterance, no context; `[CLS]` -> MLP -> softmax;
CE loss. IEMOCAP val = random 10% of S1–4 (not session-disjoint);
test = S5. MELD official splits.

### 3.2 Phase 5 — context ladder (roberta-base)
max_len=384; speaker-tagged context; target-span mean-pool concat CLS
-> MLP(2D->256); fp16; bs=8 x accum=4; encoder lr=2e-5, head lr=1e-4;
6 epochs max, patience 2 on val wF1. IEMOCAP val = same-session random
split (not session-disjoint).

| run | configuration |
|---|---|
| A past_only | k=5 past turns, CE |
| B past_future | k=4 past + k=2 future, CE |
| C +EACL | B + supervised-contrastive loss (tau=0.1, weight 0.2) toward same-class description-initialized anchors + anchor-repel (weight 0.1) |
| D +CRF | frozen B encoder -> per-utterance features -> 2-layer BiGRU(hidden 128) + linear-chain CRF over full dialogues |

### 3.3 Phase 6 — v2 arms (MELD only)
Same input as Phase-5 B. R1: roberta-base cls+target CE. R2: base +
weighted-layer-pooling token mixing + relative-speaker delta pooling
`[h_t, h_t - h_self, h_t - h_other]`, CE. R3: R2 + R-Drop. R4:
roberta-large + R2 architecture + R-Drop. Ensemble: R1+R4 probability
average @0.5 + post-hoc temperature/logit-prior adjustment.

### 3.4 Phase 7 — clean encoder (canonical recipe)

| component | specification |
|---|---|
| backbone | roberta-large (355M), sdpa attention, fp16 |
| pooling | concat(h_CLS, mean_pool(last_hidden, target_mask)) |
| head | Linear(2D->256) -> LayerNorm -> GELU -> multi-sample dropout (5 branches) -> Linear(C) |
| input layer choice | last hidden layer only |
| loss | CE + R-Drop symmetric KL, alpha=1.0, computed fp32 |
| optimizer | AdamW, wd=0.01; encoder lr=1e-5 with per-layer decay 0.95 (embeddings 0.95^24); head lr=1e-4 |
| schedule | linear, warmup 10% |
| batch | effective 32; bs=8 x accum=4 without grad checkpointing on >=20GB VRAM; bs=4 x accum=8 with grad checkpointing below |
| epochs/patience | 6 / 2, selection on val wF1 |
| IEMOCAP split | session-disjoint S1-3/S4/S5 (differs from Phase-5 protocol) |

### 3.5 Phase 7c — layer-concat variant
As 3.4, except CLS vectors of the last 4 hidden layers concatenated as
encoder output (input dim 4D instead of D); target-span pooling remains
last-layer. Run name `clean_large_lc`.

### 3.6 Phase 7d — class-weighted variant
As 3.4, except CE weighted per-class by inverse-sqrt of train frequency
(normalized). MELD weights: anger 0.816, disgust 1.652, fear 1.661,
joy 0.651, neutral 0.396, sadness 1.040, surprise 0.783. IEMOCAP:
angry 1.031, excited 1.131, frustrated 0.808, happy 1.290,
neutral 0.777, sad 0.962. Run name `clean_large_cw`; combination with
7c = `clean_large_lc_cw`.

### 3.7 Phase 7 verbalizer
As 3.4 architecture/input, except: AutoModelForMaskedLM; cloze suffix
`Overall, {speaker} feels <mask>.` appended before EOS; class score =
pretrained MLM lm_head logits at mask position, averaged over 1–2
single-token verbalizers per class (multi-token surface forms skipped):

| dataset | per-class verbalizers |
|---|---|
| IEMOCAP | happy:[ happy, glad], sad:[ sad, upset], neutral:[ neutral, calm], angry:[ angry, furious], excited:[ excited, thrilled], frustrated:[ frustrated, annoyed] |
| MELD | anger:[ angry, furious], disgust:[ disgusted, gross], fear:[ afraid, scared], joy:[ happy, joyful], neutral:[ neutral, calm], sadness:[ sad, upset], surprise:[ surprised, shocked] |

### 3.8 Phase 8 — Qwen2.5-7B-Instruct baseline

| component | specification |
|---|---|
| mode | BF16-LoRA (USE_4BIT=0), LoRA r=16 alpha=32, all projections; trainable 161.5M/7.78B params (2.08%) |
| objective | completion-only causal-LM loss (prompt positions masked -100) + `<|im_end|>` termination |
| inference | classification-by-verbalizer: single forward pass, first-token logits over label first-token ids; no generation; left-padded |
| label first-token map (MELD) | anger=(4003,'anger'), disgust=(4243,'dis'), fear=(69,'f'), joy=(4123,'joy'), neutral=(59568,'neutral'), sadness=(82114,'sad'), surprise=(19784,'sur') |
| label first-token map (IEMOCAP) | angry=(524,'ang'), excited=(39441,'exc'), frustrated=(1626,'fr'), happy=(56521,'happy'), neutral=(59568,'neutral'), sad=(82114,'sad') |
| prompt | neutral label-listing system prompt; `Dialogue context:` + [TARGET]/[FUTURE] sections + `Question: What is the emotion of {speaker} in the [TARGET] utterance?` + `Answer:`; past_k=4 fut_k=2 |
| optimizer/schedule | adamw fused/paged-8bit; cosine lr=1.5e-4, warmup 8% |
| batch/maxlen/epochs | 8 x accum 4 = 32 / 1024 / 4, patience 2 |
| contamination control | second test inference with per-dialogue anonymized Speaker_1/2/... names; delta logged |

### 3.9 Phase 8b — max arm
As 3.8 plus: R-Drop symmetric-KL (alpha=1.0) on answer-token
distributions (two forward passes per batch); invsqrt per-example
class-weighted CE (weighted-mean normalized); LoRA r=64 alpha=128;
epochs 6. Run name `qwen25_7b_rd_cw_r64`.

### 3.10 Post-hoc adjustment
Per-run temperature T and logit-prior tau selected on val wF1 or val
macroF1 grid; applied to test probabilities.

### 3.11 Cross-architecture ensembling
Per-model temperature scaling (T fit on val), then weighted probability
average; blend weight selected on val wF1. Encoder preds aligned to LLM
preds by utterance_id.

### 3.12 Phase 9 — context probes
Inference-only; trained seed-42 clean-large checkpoints; test inputs
rebuilt per condition, everything else identical:

| condition | construction |
|---|---|
| control | exact training-input reconstruction (k4/2) |
| noctx | target utterance only, no context |
| pastonly | k=4 past, 0 future |
| futureonly | 0 past, k=2 future |
| reduced_k2 | k=2 past, k=2 future |
| shuffled_past | past turns randomly permuted per sample |
| wrong_dialogue | context turns replaced by turns from a uniformly random different dialogue, same lengths/positions |

---

## 4. Results — MELD test (n=2610)

| system | val wF1 | acc | wF1 | macroF1 |
|---|---|---|---|---|
| P1 baseline (roberta-base, no ctx) | — | 0.6391 | 0.6297 | 0.4526 |
| P5-A past_only (base) | 0.6155 | 0.6467 | 0.6358 | 0.4572 |
| P5-B past_future (base) | 0.6219 | 0.6490 | 0.6414 | 0.4675 |
| P5-C +EACL | 0.6197 | 0.6425 | 0.6350 | 0.4650 |
| P5-D +BiGRU-CRF | 0.6156 | 0.6418 | 0.6354 | 0.4579 |
| P6-R1 base cls+target CE | 0.6257 | 0.6563 | 0.6524 | 0.4655 |
| P6-R2 base wlp_delta CE | 0.6203 | 0.6490 | 0.6396 | 0.4564 |
| P6-R3 base wlp_delta +RDrop | 0.6366 | 0.6571 | 0.6475 | 0.4675 |
| P6-R4 large wlp_delta +RDrop | 0.6742 | 0.6628 | 0.6570 | 0.5015 |
| P6 R1+R4 ensemble@0.5 | — | 0.6655 | 0.6587 | 0.4943 |
| P6 ens + adj(T=1.0,tau=0.1) | — | 0.6632 | 0.6589 | 0.4990 |
| P7 clean-large seed42 | 0.6966 | 0.6621 | 0.6559 | 0.4965 |
| P7 clean-large seed100 | 0.6961 | 0.6648 | 0.6642 | 0.5131 |
| P7 clean-large seed2024 | 0.6929 | 0.6632 | 0.6589 | 0.5078 |
| **P7 clean-large 3-seed mean±std** | — | **0.6634±0.0014** | **0.6597±0.0042** | **0.5058±0.0085** |
| P7c layer-concat (s42) | 0.6882 | 0.6590 | 0.6580 | 0.5090 |
| P7d invsqrt-CW (s42) | 0.6899 | 0.6648 | 0.6657 | 0.5166 |
| P7 combo lc+cw (s42) | 0.6872 | 0.6736 | 0.6753 | 0.5260 |
| P7 verbalizer (s42) | 0.6745 | 0.6674 | 0.6653 | 0.5098 |
| P8 qwen baseline (s42) | 0.6795 | 0.6609 | 0.6650 | 0.5209 |
| P8b qwen rd+cw+r64 (s42) | 0.6485 | 0.6739 | 0.6681 | 0.5109 |
| ens qwen8b+enc_s100 @0.40 | 0.7018 | 0.6728 | 0.6708 | 0.5134 |
| ens qwen8b+enc_s42 @0.05 | 0.6976 | 0.6651 | 0.6585 | 0.4956 |

### 4.1 MELD post-hoc adjusted rows (val-tuned T/tau)

| base run | adj target | T | tau | acc | wF1 | macroF1 |
|---|---|---|---|---|---|---|
| verbalizer | wf1 | 1.0 | 0.3 | 0.6640 | 0.6677 | 0.5226 |
| verbalizer | macroF1 | 0.8 | 0.3 | 0.6648 | 0.6672 | 0.5190 |
| clean_large_lc | macroF1 | 1.0 | 0.3 | 0.6529 | 0.6588 | 0.5126 |
| clean_large_cw | wf1 | 0.8 | 0.1 | 0.6605 | 0.6638 | 0.5151 |
| clean_large_lc_cw | macroF1 | 1.25 | 0.1 | 0.6621 | 0.6677 | 0.5216 |
| clean_large s100 | wf1 | 0.8 | 0.2 | 0.6609 | 0.6642 | 0.5135 |
| clean_large s100 | macroF1 | 0.8 | 0.3 | 0.6571 | 0.6625 | 0.5161 |

---

## 5. Results — IEMOCAP test (n=1622, S5)

| system | val wF1 | acc | wF1 | macroF1 |
|---|---|---|---|---|
| P1 baseline (roberta-base, no ctx) | — | 0.5549 | 0.5515 | 0.5371 |
| P5-A past_only * | 0.6816 | 0.6541 | 0.6498 | 0.6269 |
| P5-B past_future * | 0.7155 | 0.6689 | 0.6666 | 0.6510 |
| P5-C +EACL * | 0.7262 | 0.6517 | 0.6489 | 0.6282 |
| P5-D +BiGRU-CRF * | 0.7202 | 0.6578 | 0.6551 | 0.6336 |
| P7 clean-large seed42 | 0.6240 | 0.6862 | 0.6831 | 0.6620 |
| P7 clean-large seed100 | 0.5994 | 0.6813 | 0.6788 | 0.6558 |
| P7 clean-large seed2024 | 0.6179 | 0.6819 | 0.6810 | 0.6626 |
| **P7 clean-large 3-seed mean±std** | — | **0.6831±0.0027** | **0.6810±0.0022** | **0.6601±0.0038** |
| P7c layer-concat (s42) | 0.5970 | 0.6850 | 0.6863 | 0.6727 |
| P7d invsqrt-CW (s42) | 0.6219 | 0.6652 | 0.6664 | 0.6529 |
| P7 combo lc+cw (s42) | 0.5986 | 0.6776 | 0.6791 | 0.6673 |
| P7 verbalizer (s42, T4 run) | 0.6031 | 0.6825 | 0.6792 | 0.6545 |
| P7 verbalizer (s42, L4 re-run) | 0.6170 | 0.6776 | 0.6768 | 0.6642 |
| P8 qwen baseline (s42) | 0.5996 | 0.6917 | 0.6912 | 0.6816 |
| P8b qwen rd+cw+r64 (s42) | 0.6128 | 0.6893 | 0.6901 | 0.6775 |
| ens qwen8b+enc_s100 @0.55 | 0.6311 | 0.7022 | 0.7023 | 0.6855 |
| ens qwen8b+enc_s42 @0.40 | 0.6318 | 0.6973 | 0.6960 | 0.6764 |
| ens qwen8b+enc_s2024 @0.25 | 0.6232 | 0.6893 | 0.6882 | 0.6714 |

`*` Phase-5 IEMOCAP val = random same-session split (not
session-disjoint); Phase-7+ val = S4 session-disjoint. Test set
identical (S5) across all rows.

### 5.1 IEMOCAP post-hoc adjusted rows

| base run | adj target | T | tau | acc | wF1 | macroF1 |
|---|---|---|---|---|---|---|
| verbalizer (T4) | wf1 | 0.8 | 0.5 | 0.6856 | 0.6838 | 0.6624 |
| verbalizer (L4) | wf1 | 0.8 | 0.5 | 0.6702 | 0.6700 | 0.6575 |
| clean_large s42 | wf1 | 1.25 | 0.8 | 0.6850 | 0.6851 | 0.6659 |
| clean_large s100 | wf1 | 1.25 | 0.8 | 0.6819 | 0.6844 | 0.6673 |
| clean_large s2024 | wf1 | 1.0 | 0.8 | 0.6782 | 0.6787 | 0.6603 |
| clean_large_lc | wf1 | 1.0 | 0.3 | 0.6825 | 0.6846 | 0.6708 |

---

## 6. Phase-9 probe results (seed-42 clean-large checkpoints, test)

### 6.1 MELD

| condition | acc | wF1 | macroF1 | d wF1 vs control |
|---|---|---|---|---|
| control | 0.6621 | 0.6559 | 0.4965 | 0.0000 |
| noctx | 0.6625 | 0.6428 | 0.4829 | -0.0131 |
| pastonly | 0.6625 | 0.6561 | 0.5043 | +0.0002 |
| futureonly | 0.6609 | 0.6490 | 0.4838 | -0.0069 |
| reduced_k2 | 0.6686 | 0.6609 | 0.5039 | +0.0050 |
| shuffled_past | 0.6628 | 0.6553 | 0.4857 | -0.0006 |
| wrong_dialogue | 0.6375 | 0.6262 | 0.4533 | -0.0297 |

### 6.2 IEMOCAP

| condition | acc | wF1 | macroF1 | d wF1 vs control |
|---|---|---|---|---|
| control | 0.6862 | 0.6831 | 0.6620 | 0.0000 |
| noctx | 0.4618 | 0.4409 | 0.4134 | -0.2422 |
| pastonly | 0.6671 | 0.6650 | 0.6425 | -0.0181 |
| futureonly | 0.6023 | 0.5996 | 0.5780 | -0.0835 |
| reduced_k2 | 0.6480 | 0.6443 | 0.6232 | -0.0388 |
| shuffled_past | 0.6739 | 0.6704 | 0.6455 | -0.0127 |
| wrong_dialogue | 0.3576 | 0.3430 | 0.3129 | -0.3401 |

---

## 7. Error-structure measurements (test)

### 7.1 Qwen baseline (8a)
MELD: fear recall 32.0%; disgust recall 14.7%; non-neutral -> neutral
12.6%. IEMOCAP: happy->excited 25.2%; excited->happy 18.4%;
frustrated->angry 16.8%; angry->frustrated 16.5%.

### 7.2 Qwen 8b max arm
MELD: fear recall 3/50 = 6.0%; disgust recall 25/68 = 36.8%;
non-neutral -> neutral 290/1354 = 21.4%.
IEMOCAP: happy->excited 51/143 = 35.7%; excited->happy 59/299 = 19.7%;
frustrated->angry 65/381 = 17.1%; angry->frustrated 24/170 = 14.1%.

### 7.3 Cross-architecture error overlap (8b qwen vs clean-large)

| dataset | both correct | qwen-only | enc-only | neither | union acc |
|---|---|---|---|---|---|
| MELD (n=2610) | 1518 | 241 | 210 | 641 | 0.754 |
| IEMOCAP (n=1622) | 967 | 151 | 146 | 358 | 0.779 |

### 7.4 Confusion-pair counts, Phase-5 ladder (test)
IEMOCAP happy->excited: 42 baseline -> 48(B)/47(C)/47(D);
frustrated->angry: 54 -> 49/47/44; angry->frustrated: 38 -> 34/40/41.
MELD joy->neutral: 88 -> 92/90/83; sadness->neutral: 79 -> 72/73/62;
anger->neutral: 78 -> 68/75/65. Fear recall: 0.20 -> 0.14/0.20/0.14;
disgust recall: 0.147 -> 0.235/0.206/0.191.
CRF transition matrices: inertia 0.163 vs random 0.167 (IEMOCAP);
0.142 vs 0.143 (MELD).

---

## 8. Contamination controls (MELD, test wF1 named vs anonymized)

| model | named | anonymized | delta |
|---|---|---|---|
| qwen baseline 8a | 0.6650 | 0.6679 | -0.003 |
| qwen 8b max arm | 0.6681 | 0.6624 | +0.0057 |

---

## 9. Training-dynamics record

val wF1 per epoch (selection basis); stopping epoch and best epoch;
wall time; peak VRAM.

| run | val wF1 curve by epoch | stop (best) | time | peak mem |
|---|---|---|---|---|
| P7 clean s42 MELD | .6041/.6640/.6759/.6916/.6864/.6966 | ep6 (ep6) | 29.6min | 9.6GB |
| P7 clean s100 MELD | .6303/.6579/.6679/.6961/.6851/.6938 | ep6 (ep4) | 29.5min | 9.6GB |
| P7 clean s2024 MELD | .6031/.6538/.6787/.6827/.6850/.6929 | ep6 (ep6) | 29.5min | 9.6GB |
| P7 clean s42 IEMOCAP | .5276/.5931/.6223/.6240/.6123/.6173 | ep6 (ep4) | 16.3min | 11.8GB |
| P7 clean s100 IEMOCAP | .5470/.5994/.5982/.5932 | ep4 (ep2) | 10.8min | 11.8GB |
| P7 clean s2024 IEMOCAP | .5667/.6145/.6179/.5910/.5947 | ep5 (ep3) | 13.6min | 11.8GB |
| P7c lc MELD | .6246/.6686/.6790/.6882/.6787/.6848 | ep6 (ep4) | 29.3min | 9.8GB |
| P7c lc IEMOCAP | .5454/.5761/.5970/.5895/.5968 | ep5 (ep3) | 13.4min | 12.1GB |
| P7d cw MELD | .6302/.6662/.6875/.6784/.6899/.6880 | ep6 (ep5) | 29.2min | 9.6GB |
| P7d cw IEMOCAP | .5362/.6029/.6219/.6209/.6054 | ep5 (ep3) | 13.4min | 11.8GB |
| combo MELD | .6440/.6711/.6872/.6786/.6760 | ep5 (ep3) | 24.5min | 9.8GB |
| combo IEMOCAP | .5328/.5791/.5986/.5894/.5874 | ep5 (ep3) | 13.5min | 12.1GB |
| verbalizer MELD (T4) | .6563/.6736/.6493/.6736/.6733/.6745 | ep6 (ep6) | 89.7min | 6.6GB |
| verbalizer IEMOCAP (T4) | .5578/.6031/.5885/.5725 | ep4 (ep2) | 32.1min | 6.7GB |
| verbalizer IEMOCAP (L4) | .5604/.5873/.5976/.5635/.6170/.6132 | ep6 (ep5) | 18.7min | 12.4GB |
| qwen 8a MELD | best ep1 val 0.6795 | ep3 (ep1) | 42min | — |
| qwen 8a IEMOCAP | best ep3 val 0.5996; ep4 train loss 0.0105 | ep4 (ep3) | 33min | — |
| qwen 8b MELD | .6485/.6452/.6460 | ep3 (ep1) | 85.0min | 21.4GB |
| qwen 8b IEMOCAP | .5373/.5791/.6128/.5909/.5889 | ep5 (ep3); ep5 train loss 0.0137 | 80.3min | 24.7GB |

Encoder runs on NVIDIA L4 unless noted; verbalizer T4 runs with grad
checkpointing (bs=4 x accum=8); qwen runs on A100-40GB BF16-LoRA.

---

## 10. Fixed-seed replication measurement (unintentional)

verbalizer IEMOCAP trained twice with identical seed/config, differing
only in GPU/memory config (T4, grad-checkpointing bs4x8 vs L4, bs8x4):
test wF1 0.6792 vs 0.6768 (delta 0.0024); val peaks ep2 0.6031 vs
ep5 0.6170.

---

## 11. External reference numbers (as published, own protocols)

| system | MELD wF1 | IEMOCAP wF1 |
|---|---|---|
| InstructERC LLaMA2-7B | 0.6915 | 0.7139 |
| InstructERC LLaMA-3-8B | 0.6725 | — |
| VowelPrompt LLaMA-4-Scout-17B | 0.7012 | — |
| EmoBERTa-large (5-seed) | 0.6561 | — |
| discriminative cluster (Skier/DualGATs/MPLP) | 0.663–0.674 | — |
| AMB-DSGDN text-only branch | 0.6578 | — |
| AMB-DSGDN full multimodal | 0.6618 | — |

---

## 12. Artifact locations

| artifact class | location |
|---|---|
| encoder checkpoints/preds/meta/summaries | `MyDrive/p7_artifacts/win_victory/phase7/{meld,iemocap}/` |
| LLM adapters/preds/summaries | `MyDrive/p8_artifacts/win_victory/phase8/{meld,iemocap}/` |
| probe results | `MyDrive/p7_artifacts/win_victory/phase9/phase9_diagnostics_final_three_seed_run_clean_large.{csv,json}` |
| per-run provenance | `meta_<run>.json` beside each ckpt (seed, flags, val curve, GPU, timestamp) |
| code | github.com/sgimayank/VAD_16Dec @ main |
