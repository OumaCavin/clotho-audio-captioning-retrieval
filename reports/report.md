# Text-to-audio retrieval built on audio captioning with Gemma 4 E2B

**Authors:** Cavin Otieno, Gayanukaa
**Dataset:** Clotho v2.1 (Zenodo record 4783391, DOI 10.5281/zenodo.4783391)
**Model:** `google/gemma-4-E2B-it`, LoRA fine-tuned on the development split

---

## 1. The question

A dedicated audio-text retrieval model such as CLAP reads the waveform directly.
A caption-based pipeline never touches the waveform at retrieval time: it
describes each clip once, then retrieves over the text. That description is a
bottleneck, and the usual argument against it is that a caption throws away
everything it does not put into words.

This study measures how much that costs. Gemma 4 E2B, a 2.3B-effective-parameter
generalist vision-language-audio model with no audio-captioning benchmark of its
own, captions every clip in the Clotho v2.1 evaluation split. Those generated
captions become the gallery. A written query is one of the five human captions
of a clip, and the system's job is to find that clip among 1,044 distractors.

The whole pipeline runs twice, with and without a LoRA adapter, and the two arms
differ in nothing but the weights.

**Status of the numbers below.** The code, the protocol and the analysis are
complete. The measured tables are marked *pending GPU run* because this
environment has no accelerator. Published reference figures are given alongside
them so the scale is not in doubt, and every table states which protocol
produced it. No number in this report is estimated or filled in by hand.

---

## 2. Why this is not a straightforward image-pipeline port

Three properties of the setting drive most of the design, and each one has a way
of failing silently rather than by raising.

**The queries are correlated.** Clotho ships five human captions per clip, so a
1,045-clip split is 5,225 queries, not 5,225 independent observations. Treating
them as independent understates every confidence interval. All intervals here
are a cluster bootstrap that resamples whole clips and moves all five of a
clip's queries together; resampling queries individually gives intervals roughly
twice as narrow as the data supports. The zero-shot versus fine-tuned contrast is
*paired* on clips for the same reason, and for a second one: both arms are
scored on the same clips, so pairing cancels the between-clip variance, which
dominates the comparison.

**Protocol B is not Protocol A.** The in-split academic protocol used by the CLAP
paper (arXiv:2211.06687, Table 3) makes the gallery the whole split and uses all
five captions as queries. The DCASE challenger protocol uses a disjoint
1,000-clip gallery with one caption per clip. Scores from the two are not
comparable, and confusing them is the single easiest way to produce a
plausible-looking wrong number. Every result file records which protocol
produced it.

**With one relevant item per query, mAP@10 is not R@10.** Average precision over
a single relevant document collapses to `1/rank` inside the cut-off and zero
outside it. This is why the report quotes both and why they differ.

---

## 3. Method

### 3.1 Captioning

Both conditions share one prompt, one decoding configuration and one gallery:

| Setting | Value | Why |
|---|---|---|
| Prompt | one-sentence audio caption, 10-20 words | matches the Clotho reference style |
| Decoding | greedy (`do_sample: false`) | sampling would make re-runs differ for reasons unrelated to the adapter |
| `max_new_tokens` | 64 | reference captions average about 12 words |
| dtype | `bfloat16` | fp16 overflows on a T4 |

Greedy decoding is the load-bearing choice. With sampling on, the two conditions
would not be comparable: re-running would change the captions for reasons having
nothing to do with the weights.

### 3.2 Fine-tuning

LoRA on the text decoder only, `r=16`, `alpha=32`, three epochs over the 3,839
development clips. The 305M audio encoder stays frozen, which matches the
pre-training recipe and keeps the run on a single GPU.

Three settings are not optional, and each fails without an error message:

| Setting | What goes wrong if it is changed |
|---|---|
| `remove_unused_columns: false` | TRL's `SFTTrainer` drops the audio columns before the forward pass and the sample trains as text-only |
| `use_cache` left `True` | turning it off for gradient checkpointing corrupts attention on this architecture |
| `tune_audio_encoder: false` | Gemma 4 wraps every tower projection in `Gemma4ClippableLinear`, which PEFT cannot wrap. The target modules are left unset so PEFT applies its Gemma 4 aware defaults, which reach the text decoder only, and the towers are excluded by name |

A fourth is not a setting but an artefact: `processor.save_pretrained()` strips
the feature extractor, so a processor reloaded from disk silently drops audio
tokens and the model captions noise. `verify_processor()` raises at load instead.
The trainer asserts the initial loss lands in 10-20; a loss near 2-3 means the
audio tokens never arrived.

### 3.3 Retrieval

Four systems, all under Protocol B on the evaluation split (1,045 clips,
5,225 queries):

| System | What it is |
|---|---|
| `oracle_human_captions` | the five human captions as the clip description. The ceiling a lossless captioner would reach. Not a buildable system. |
| `gemma4_e2b_{condition}_dense` | generated captions, dense retrieval. **The actual system.** |
| `gemma4_e2b_{condition}_bm25` | the same captions, lexical retrieval. A control on how much signal is plain word overlap. |
| `clap_*` | a dedicated audio-text model on the waveform. The practical reference point. |

The oracle row is the most informative single number in the study. It separates
two very different explanations for a low score: the captioner lost information,
or the text encoder and the 1,045-clip gallery are the binding constraint. If
the oracle is also weak, no amount of better captioning helps.

### 3.4 Failure analysis

Every query outside the top 10 is assigned to one of six categories, computed
from measurable signals rather than by reading captions by hand:

| Category | Signal | Remedy |
|---|---|---|
| `lexical_mismatch` | BM25 would have ranked it far better | fuse rankings, or add a cross-encoder |
| `caption_omits_detail` | the query names something the caption never mentions | richer captions, or several per clip |
| `ambiguous_gallery` | a distractor matches on independent evidence | not a captioner defect |
| `caption_too_generic` | accurate, but no discriminative detail | fine-tune on the target vocabulary |
| `gallery_confusion` | a different instance of the same sound source | needs fine-grained acoustic discrimination |
| `wrong_audio_content` | the caption describes content not dominant in the clip | check preprocessing and grounding |

The category determines the remedy, which is why the split is worth more than a
single recall number: a too-generic caption needs a better captioner, a lexical
mismatch needs a re-ranker, and a gallery-confusion failure needs acoustic detail
that no caption can supply.

---

## 4. Results

### 4.1 Captioning

Reference bands for the Clotho evaluation split from the published literature:
CIDEr around 0.55-0.65, SPICE around 0.11-0.14, METEOR around 0.25-0.28.

| Metric | Zero-shot | Fine-tuned | Published band |
|---|---|---|---|
| CIDEr | *pending GPU run* | *pending GPU run* | 0.55-0.65 |
| SPICE | *pending GPU run* | *pending GPU run* | 0.11-0.14 |
| METEOR | *pending GPU run* | *pending GPU run* | 0.25-0.28 |
| BERTScore (rescaled) | *pending GPU run* | *pending GPU run* | - |

Scores are computed with `aac-metrics`, the reference implementation maintained
by the Clotho authors, which applies one consistent tokenisation convention
across every metric. That consistency is what makes them comparable to the
literature.

BERTScore is reported rescaled against its baseline. Raw BERTScore sits between
0.85 and 0.95 on Clotho for *every* model, because all captions share vocabulary,
so the raw number carries almost no signal and would make the two conditions look
identical.

### 4.2 Retrieval

All values are R@1 / R@5 / R@10 under Protocol B, with 95% cluster-bootstrap
intervals over clips.

| System | R@1 | R@5 | R@10 |
|---|---|---|---|
| `gemma4_e2b_zero_shot_dense` | *pending GPU run* | *pending GPU run* | *pending GPU run* |
| `gemma4_e2b_fine_tuned_dense` | *pending GPU run* | *pending GPU run* | *pending GPU run* |
| `gemma4_e2b_zero_shot_bm25` | *pending GPU run* | *pending GPU run* | *pending GPU run* |
| `gemma4_e2b_fine_tuned_bm25` | *pending GPU run* | *pending GPU run* | *pending GPU run* |
| `oracle_human_captions` | *pending GPU run* | *pending GPU run* | *pending GPU run* |
| `clap_*` | *pending GPU run* | *pending GPU run* | *pending GPU run* |

Published references on this split under Protocol B, for scale:

| System | R@1 | R@5 | R@10 | mAP@10 |
|---|---|---|---|---|
| CLAP + HTS-AT | 0.167 | 0.411 | 0.541 | 0.21 |
| DCASE 2022 baseline | 0.03 | 0.11 | 0.19 | - |
| Wu et al. | 0.126 | 0.334 | 0.452 | - |

The DCASE row is Protocol A territory and is listed only to show how far apart the
two conventions are: a score can move by a factor of five purely by choosing the
gallery.

### 4.3 The fine-tuning contrast

| Metric | Difference (fine-tuned minus zero-shot) | Cohen's dz | Verdict |
|---|---|---|---|
| R@1 | *pending GPU run* | *pending GPU run* | *pending GPU run* |
| R@5 | *pending GPU run* | *pending GPU run* | *pending GPU run* |
| R@10 | *pending GPU run* | *pending GPU run* | *pending GPU run* |
| mAP@10 | *pending GPU run* | *pending GPU run* | *pending GPU run* |

Read the paired interval, not the two separate ones. Overlapping individual
intervals do not mean the conditions are indistinguishable, and non-overlapping
ones are not by themselves proof either. An interval containing zero means this
experiment did not separate the arms, and reporting it as such is the honest
outcome. Fine-tuning a 2.3B-parameter model on 3,839 clips for three epochs is a
plausible recipe for a real improvement *or* for no detectable change, and the
interval is what distinguishes the two.

---

## 5. Compute cost per stage

Costs are measured, not estimated. Each stage records its own wall clock, peak
VRAM and throughput. Time is accelerator-resident wall clock; the 7 GiB Clotho
download is a network cost and is deliberately not folded into the compute
stages. Every dollar figure carries the GPU model and its hourly rate, since the
same wall clock differs by about 7x between a T4 and an H100.

| Stage | Wall clock | GPU | Peak VRAM | Cost (USD) |
|---|---|---|---|---|
| `caption_zero_shot` | *pending GPU run* | - | - | *pending GPU run* |
| `finetune` | *pending GPU run* | - | - | *pending GPU run* |
| `caption_fine_tuned` | *pending GPU run* | - | - | *pending GPU run* |
| `retrieval_*` | *pending GPU run* | - | - | *pending GPU run* |
| **Total** | *pending GPU run* | - | - | *pending GPU run* |

Two honest caveats:

- Failure analysis needs the query embeddings, which are not persisted, so that
  stage re-runs retrieval from scratch. It is a second bill for work the
  evaluation stage already paid for. The reported total reads only the
  evaluation report so retrieval is not double-counted, which means the true
  compute spent is somewhat higher than the total shown.
- The retrieval figure includes the oracle, which is recomputed once per
  condition even though it does not depend on the condition.

Reported CO2 is electricity at 386 g/kWh with a PUE of 1.1 applied separately, so
facility overhead is visible rather than buried inside the rate.

---

## 6. Failure analysis

Category shares over the queries outside the top 10:

| Category | Share | Mean rank | Remedy |
|---|---|---|---|
| `lexical_mismatch` | *pending GPU run* | *pending GPU run* | fuse rankings, or add a cross-encoder |
| `caption_omits_detail` | *pending GPU run* | *pending GPU run* | richer captions, or several per clip |
| `ambiguous_gallery` | *pending GPU run* | *pending GPU run* | not a captioner defect |
| `caption_too_generic` | *pending GPU run* | *pending GPU run* | fine-tune on the target vocabulary |
| `gallery_confusion` | *pending GPU run* | *pending GPU run* | fine-grained acoustic discrimination |
| `wrong_audio_content` | *pending GPU run* | *pending GPU run* | check preprocessing and grounding |

---

## 7. Threats to validity

**The gallery is the hardest version of the task.** Protocol B searches 1,045
clips. DCASE searches a disjoint 1,000-clip gallery, which is marginally
easier but not comparable. Absolute numbers here should be read against the
Protocol B column of the reference table, never against a DCASE figure.

**One caption per clip, five queries per clip.** The system writes a single
description per clip but is queried five times, in five different ways. A clip
that needs two captions to describe is structurally penalised. This is the
"`caption_omits_detail`" category made measurable.

**A generalist model on an unfamiliar task.** Gemma 4 E2B has no published
audio-captioning benchmark, so there is no prior to calibrate against. The
zero-shot arm is therefore expected to be weak, and the interesting quantity is
the gap the adapter closes, not the absolute level.

**The lexical control is not a fair retrieval system.** BM25 over generated
captions is a diagnostic, not a competitor. It tells us whether the caption
carries the words the query uses, not whether a hybrid would win.

**The bootstrap is percentile, not BCa.** With 1,045 clusters this is adequate,
but percentile intervals are slightly asymmetric for skewed statistics and would
understate coverage in the tails.

---

## 8. What a caption-based pipeline actually costs you

The transferable finding is the *shape* of the decomposition, which the oracle
row makes visible regardless of the pending numbers. Text-to-audio retrieval on
a generalist model decomposes into three separable losses:

1. **Caption loss**: what the captioner fails to put into words.
2. **Encoder loss**: information present in the caption that the sentence
   encoder does not read.
3. **Gallery loss**: the intrinsic difficulty of 1,045 near-duplicate
   environmental recordings, which no caption quality can fix.

The BM25 row separates (1) from (2). If BM25 beats dense retrieval on generated
captions, the information is in the caption and the encoder is the bottleneck,
which makes a cross-encoder or rank fusion the cheapest fix by a wide margin. If
BM25 is much worse, the captions are too generic for exact overlap to help
either, and the captioner is the bottleneck.

That is the practical answer to "how close can this get": the distance to a
dedicated audio-text model is not one number but three separable ones, and only
the third is irreducible.

---

## 9. Reproducing

```bash
python scripts/download_clotho.py
python scripts/run_captioning.py  --config configs/zeroshot.yaml --condition zero_shot
python scripts/run_finetune.py    --config configs/finetune.yaml
python scripts/run_captioning.py  --config configs/finetune.yaml --condition fine_tuned
python scripts/run_retrieval_eval.py --conditions zero_shot fine_tuned --with-clap
python scripts/run_failure_analysis.py --condition zero_shot
python scripts/make_figures.py
python -m pytest tests/ -q
python -m ruff check src tests scripts
python -m mypy src scripts
```

`notebooks/clotho_audio_captioning_retrieval.ipynb` runs the same pipeline in
order on a Colab GPU runtime and writes every table in this report. Set
`FAST_MODE = True` for a roughly 40-minute subset rehearsal before committing
GPU hours.

The modelling stack comes from the `gpu` extra, and its versions are floors
rather than pins: `transformers >= 5.5.2`, `peft >= 0.19.0`, `trl >= 1.4.0`
and `torchvision >= 0.22.1`, with nothing capped from above. The code is
written against the names that survive the whole 5.x line and translates the
library-specific ones at the boundary, so a newer release does not need a new
commit. Transformers removed the deprecated `TrainingArguments.warmup_ratio`
in 5.15.0, which is why the fine-tune stage passes the warmup fraction as
`warmup_steps` and checks every keyword argument against the installed
`trl.SFTConfig` before it builds a configuration.

## 10. References

- Clotho v2.1, Zenodo record 4783391, DOI 10.5281/zenodo.4783391
- LAION-CLAP: Wu et al., *Contrastive Language-Audio Pretraining*, arXiv:2211.06687
- DCASE 2022 Audio-to-Audio Retrieval Challenge task description
- `aac-metrics`, the reference audio-captioning evaluation package
- Gemma 4 technical report and model card, for the audio input contract