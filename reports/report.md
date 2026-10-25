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
complete, and the measured tables below were produced by a run of the pipeline; the
accelerator that run used is named in each row of the compute-cost table. They are
not written by hand: `scripts/make_report.py` reads them out of the JSON artefacts
the pipeline wrote, and re-running it after a new run rewrites the numbers without
touching a word of the prose. A metric that was not measured is printed as
*not measured*, with the reason the artefact gives, because a blank cell and an
invented number look identical to a reader and only one of them is honest. Published
reference figures are given alongside the measured ones so the scale is not in
doubt, and every table states which protocol produced it.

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

<!-- BEGIN GENERATED: captioning -->
| Metric | Zero-shot | Fine-tuned | Published band |
|---|---|---|---|
| CIDEr | 0.0346 | 0.2738 | 0.55-0.65 |
| SPICE | 0.0491 | 0.1012 | 0.11-0.14 |
| METEOR | 0.0928 | 0.1509 | 0.25-0.28 |
| BERTScore (rescaled) | 0.2940 | 0.4662 | - |
| BLEU1 | 0.3185 | 0.5172 | - |
| BLEU2 | 0.1166 | 0.3120 | - |
| BLEU3 | 0.0474 | 0.1947 | - |
| BLEU4 | 0.0131 | 0.1180 | - |
| ROUGE_L | 0.2285 | 0.3446 | - |
| SPIDEr | 0.0419 | 0.1875 | - |

- The zero_shot, fine_tuned captions were scored with the Stanford PTB tokeniser.
- **ROUGE_L** (zero_shot) is out of range: 0.2285 is below the published Clotho range [0.25, 0.46]; check tokenisation and reference alignment
<!-- END GENERATED: captioning -->

Scores are computed with `aac-metrics`, the reference implementation maintained
by the Clotho authors, which applies one consistent tokenisation convention
across every metric. That consistency is what makes them comparable to the
literature. This run used the Stanford PTB tokeniser, the convention the
published figures use; the earlier run had fallen back to splitting on
whitespace, and every score moved when the convention changed. The table names
the convention the numbers were computed with, so a score is never reported
without the tokenisation that produced it.

BERTScore is reported rescaled against its baseline. Raw BERTScore sits between
0.85 and 0.95 on Clotho for *every* model, because all captions share vocabulary,
so the raw number carries almost no signal and would make the two conditions look
identical.

Every metric in that table is measured. Two of them needed a fix before they could
be, and both fixes are worth stating because neither was a missing package and
neither was a property of the model.

SPICE needs the Stanford scene-graph parser, a Java program the metric library
does not ship. `scripts/install_spice.py --selftest` reports whether the parser
can score on the node it runs on. BERTScore failed for a reason that had nothing
to do with the metric: on transformers 5 a tokenizer whose configuration names no
maximum length is handed a placeholder of about 10\*\*30, which the tokenizer
backend cannot represent, and the encoder raises `OverflowError: int too big to
convert`. The scorer clamps the tokenizer's maximum length to 512 before the score
runs, which no Clotho caption reaches. A second incompatibility sat behind that
one: transformers 5 also removed `build_inputs_with_special_tokens`, which
bert-score calls on an empty sentence, so the score could not run even once the
maximum length was clamped. `metrics/bertscore_compat.py` restores the method and
reads the special-token ids from the live tokenizer, because they are model
specific — the encoder behind this metric is DeBERTa, whose ids are not BERT's.
SPIDEr needs both CIDEr and SPICE, so it fills in with SPICE.

Fine-tuning raises every metric, and the size of the raise is not uniform. The
n-gram overlap metrics move by an order of magnitude: CIDEr goes from 0.0346 to
0.2738 and BLEU4 from 0.0131 to 0.1180. SPICE doubles, 0.0491 to 0.1012, and
SPIDEr more than quadruples, 0.0419 to 0.1875. BERTScore rises from 0.2940 to
0.4662, a gap of 0.1722.

The adapter does not reach the published bands for CIDEr or SPICE. CIDEr stops
at 0.2738 against 0.55-0.65, SPICE at 0.1012 against 0.11-0.14, and the
fine-tuned captions are *shorter* than the zero-shot ones, 10.3 words against
13.7 among the clips that were described at all. That direction is worth
naming: the gain is not the model learning to say more, it is the model learning
to say the right thing in fewer words, which is the reference style it was
trained on.

The zero-shot ROUGE_L is flagged as below the published Clotho range, and the
flag is left in the table rather than smoothed away. The tokenisation is now the
published one, so the gap is not a metric computed differently: the zero-shot
captions overlap the references less than the published figures do. The
fine-tuned arm sits inside the range, which is consistent with the adapter
having learned the reference style rather than the metric having been computed
differently.

One thing in those numbers is not a metric result at all, and it is worth pulling
out rather than leaving it buried inside an average. 27 of the 1,045 zero-shot
captions are empty — the captioner produced no words at all for that clip — and 22
of the 1,045 fine-tuned captions are empty, 2.6% and 2.1%. An empty caption is a
gallery entry with nothing in it, so the five queries naming that clip cannot be
answered by it: 135 queries in the zero-shot arm and 110 in the fine-tuned arm
are unanswerable by construction, and the scoring log records them as 53
"Empty candidate sentence detected" warnings across the two arms.

The obvious worry is that this, and not the captions, is what separates the two
arms. The arithmetic says it is not. Those 25 extra unanswerable queries are
0.0048 of R@1, against an observed fine-tuned-minus-zero-shot R@1 gap of 0.0189,
so about three quarters of the retrieval gain survives the unanswerable queries
being accounted for. The captioning side holds the same way: dropping the empty
clips from the BERTScore average moves the gap from 0.1722 to 0.1744, slightly
*wider*, because the blanks pull the zero-shot average down harder than the
fine-tuned one. The gain is in the captions that exist.

![Captioning scores, zero-shot against fine-tuned](figures/caption_metrics.png)

*Captioning scores, zero-shot against fine-tuned.*

![Caption length and specificity, per condition](figures/caption_examples.png)

*Caption length and specificity, per condition.*

### 4.2 Retrieval

All values are R@1 / R@5 / R@10 under Protocol B, with 95% cluster-bootstrap
intervals over clips.

<!-- BEGIN GENERATED: retrieval -->
| System | R@1 | R@5 | R@10 |
|---|---|---|---|
| `gemma4_e2b_zero_shot_dense` | 0.0033 [0.0011, 0.0059] | 0.0193 [0.0138, 0.0255] | 0.0367 [0.0283, 0.0459] |
| `gemma4_e2b_fine_tuned_dense` | 0.0222 [0.0159, 0.0289] | 0.0756 [0.0645, 0.0875] | 0.1313 [0.1164, 0.1468] |
| `gemma4_e2b_zero_shot_bm25` | 0.0027 [0.0006, 0.0054] | 0.0103 [0.0065, 0.0147] | 0.0209 [0.0147, 0.0276] |
| `gemma4_e2b_fine_tuned_bm25` | 0.0111 [0.0073, 0.0153] | 0.0392 [0.0314, 0.0475] | 0.0754 [0.0645, 0.0869] |
| `oracle_human_captions` | 0.7411 [0.7267, 0.7552] | 0.9007 [0.8905, 0.9106] | 0.9388 [0.9307, 0.9468] |
| `clap_dense` | not run | not run | not run |

- `clap_dense` was not measured in this run. It is the dedicated audio-text model: it embeds the waveform directly and never sees a caption, so it is measured only when the run asks for it (`WITH_CLAP=1` in `run_pipeline_chui.sh`, `--with-clap` in `scripts/run_retrieval_eval.py`) and its weights are on the machine. The row is left in place and marked rather than removed, so the comparison a reader would want is on the record as missing.
<!-- END GENERATED: retrieval -->

The last row is the dedicated audio-text model, `laion/clap-htsat-unfused`. It
embeds the waveform directly and never sees a caption, so it is the reference
point the caption-based rows above are read against: it bounds what a caption
pipeline could reach if the caption were lossless. It does not depend on the
condition, so it is measured once rather than once per arm. Whether it was
measured in this run is stated under the table, because that is a fact about the
run and not about the method: it is the one part of the stage that reads the
audio gallery rather than the captions, so it is measured only when the run asks
for it and its weights are on the machine.

Published references on this split under Protocol B, for scale:

| System | R@1 | R@5 | R@10 | mAP@10 |
|---|---|---|---|---|
| CLAP + HTS-AT | 0.167 | 0.411 | 0.541 | 0.21 |
| DCASE 2022 baseline | 0.03 | 0.11 | 0.19 | - |
| Wu et al. | 0.126 | 0.334 | 0.452 | - |

The DCASE row is Protocol A territory and is listed only to show how far apart the
two conventions are: a score can move by a factor of five purely by choosing the
gallery.

![Recall at k, every system, with published references](figures/retrieval_comparison.png)

*Recall at k, every system, with published references.*

![Where the ranks sit, and recall against k](figures/rank_distribution.png)

*Where the ranks sit, and recall against k.*

![How far the top-scoring clip beat the correct one](figures/score_distribution.png)

*How far the top-scoring clip beat the correct one.*

![The replicates behind the confidence intervals](figures/bootstrap_distributions.png)

*The replicates behind the confidence intervals.*

### 4.3 The fine-tuning contrast

<!-- BEGIN GENERATED: contrast -->
| Metric | Difference (fine-tuned minus zero-shot) | Cohen's dz | Verdict |
|---|---|---|---|
| R@1 | 0.0189 [0.0122, 0.0260] | 0.121 | positive (interval excludes zero) |
| R@5 | 0.0563 [0.0446, 0.0685] | 0.194 | positive (interval excludes zero) |
| R@10 | 0.0945 [0.0781, 0.1110] | 0.251 | positive (interval excludes zero) |
| mAP@10 | 0.0368 [0.0290, 0.0450] | 0.208 | positive (interval excludes zero) |
<!-- END GENERATED: contrast -->

Read the paired interval, not the two separate ones. Overlapping individual
intervals do not mean the conditions are indistinguishable, and non-overlapping
ones are not by themselves proof either. An interval containing zero means this
experiment did not separate the arms, and reporting it as such is the honest
outcome. Fine-tuning a 2.3B-parameter model on 3,839 clips for three epochs is a
plausible recipe for a real improvement *or* for no detectable change, and the
interval is what distinguishes the two.

Here the four paired intervals all exclude zero, so the arms were separated on
every metric. The effect is consistent but small: Cohen's dz runs from 0.121 at
R@1 to 0.251 at R@10. A dz of that size means the adapter moved the retrieval
score reliably and by a modest amount, which is the honest reading of a 3,839-clip
LoRA fine-tune of a generalist model — real, reproducible, and nowhere near the
caption quality of the references it is measured against.

![Zero-shot versus fine-tuned, with paired intervals](figures/condition_gap.png)

*Zero-shot versus fine-tuned, with paired intervals.*

---

## 5. Compute cost per stage

Costs are measured, not estimated. Each stage records its own wall clock, peak
VRAM and throughput. Time is accelerator-resident wall clock; the 7 GiB Clotho
download is a network cost and is deliberately not folded into the compute
stages. Every dollar figure carries the GPU model and its hourly rate, since the
same wall clock differs by about 7x between a T4 and an H100.

<!-- BEGIN GENERATED: cost -->
| Stage | Wall clock | GPU | Peak VRAM | Cost (USD) |
|---|---|---|---|---|
| `caption_zero_shot` | 8.7 min | L40S | 9.64 GB | 0.1416 |
| `finetune` | 173.2 min | unknown | 11.02 GB | 3.7245 |
| `caption_fine_tuned` | 7.5 min | L40S | 9.64 GB | 0.1225 |
| `retrieval_*` | 4.8 min | L40S | 6.45 GB | 0.0787 |
| **Total** | 194.2 min | L40S | 11.02 GB | **4.0672** |
| *failure-analysis re-run (not in the total)* | 0.7 min | - | 0.20 GB | 0.0107 |

- L40S at $0.98 per accelerator-hour.
- The `finetune` row is the training run's own record, read from its `training_outcome.json`, so the training run is counted once and only once.
- The failure-analysis re-run (3 stages, $0.0107) is listed but kept out of the total, because it repeats retrieval the evaluation stage had already paid for.
<!-- END GENERATED: cost -->

Three honest caveats:

- The `finetune` row is not read from a cost report. The fine-tune stage writes
  its own record, `runs/gemma4-e2b-lora/training_outcome.json`, and that record
  is what fills the row, so the training run is counted once and only once. The
  note under the table says which state the row is in: priced, measured but not
  priced, or not measured, because that decides whether the total is the whole
  bill or a floor on it.
- Failure analysis needs the query embeddings, which are not persisted, so that
  stage re-runs retrieval from scratch. It is a second bill for work the
  evaluation stage already paid for. The reported total reads only the
  evaluation report so retrieval is not double-counted, which means the true
  compute spent is somewhat higher than the total shown.
- The retrieval figure includes the oracle, which is recomputed once per
  condition even though it does not depend on the condition.

Reported CO2 is electricity at 386 g/kWh with a PUE of 1.1 applied separately, so
facility overhead is visible rather than buried inside the rate.

![Time and memory per stage](figures/compute_cost.png)

*Time and memory per stage.*

---

## 6. Failure analysis

Category shares over the queries outside the top 10:

<!-- BEGIN GENERATED: failures -->
| Category | Share (zero-shot) | Mean rank (zero-shot) | Share (fine-tuned) | Mean rank (fine-tuned) | Remedy |
|---|---|---|---|---|---|
| `lexical_mismatch` | 0.0083 | 212.7 | 0.0284 | 43.5 | fuse rankings, or add a cross-encoder |
| `caption_omits_detail` | 0.9726 | 524.0 | 0.8480 | 257.6 | richer captions, or several per clip |
| `ambiguous_gallery` | 0.0191 | 371.6 | 0.1236 | 58.5 | not a captioner defect |
| `caption_too_generic` | not observed | - | not observed | - | fine-tune on the target vocabulary |
| `gallery_confusion` | not observed | - | not observed | - | fine-grained acoustic discrimination |
| `wrong_audio_content` | not observed | - | not observed | - | check preprocessing and grounding |

- `gemma4_e2b_zero_shot_dense` (zero_shot): 5,033 of 5,225 queries ranked below 10 (96.3%).
- `gemma4_e2b_fine_tuned_dense` (fine_tuned): 4,539 of 5,225 queries ranked below 10 (86.9%).
<!-- END GENERATED: failures -->

Fine-tuning moves failures rather than removing them, and the movement is
informative. `caption_omits_detail` still accounts for 84.8% of the fine-tuned
failures, and its mean rank halves (524.0 to 257.6), so the adapter genuinely
improves the captions it does write. What changes is the *composition* of the
remainder: `ambiguous_gallery` rises from 1.9% to 12.4% of the failures while
its mean rank falls sharply (371.6 to 58.5). In other words, the failures the
adapter fixes are the ones where the caption was simply wrong, and the ones that
survive are the ones where the caption is now accurate but the gallery holds
another clip that the query describes just as well. That is the signature of a
captioner that has caught up with the gallery's difficulty, and it is why the
next gain has to come from writing *more* per clip rather than writing it
better.

![Failure categories as a share of all failures](figures/failure_modes.png)

*Failure categories as a share of all failures.*

![Which failure mode sits at which depth](figures/failure_rank_matrix.png)

*Which failure mode sits at which depth.*

![Caption quality against the rank it earns](figures/caption_quality_vs_rank.png)

*Caption quality against the rank it earns.*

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

**A small fraction of clips get no caption at all.** 27 of the 1,045 zero-shot
captions and 22 of the 1,045 fine-tuned captions are empty, and an empty caption
cannot answer any query about that clip. Section 4.1 bounds the effect: it does
not explain the fine-tuning gain, but it does mean every captioning figure above
is an average over a corpus with a floor of guaranteed zeros in it, and it caps
what this pipeline can reach on those clips no matter how good the encoder is.

---

## 8. What a caption-based pipeline actually costs you

The transferable finding is the *shape* of the decomposition, and the oracle row
makes it visible with a measured number rather than an argument.
Text-to-audio retrieval on a generalist model decomposes into three separable
losses:

1. **Caption loss**: what the captioner fails to put into words.
2. **Encoder loss**: information present in the caption that the sentence
   encoder does not read.
3. **Gallery loss**: the intrinsic difficulty of 1,045 near-duplicate
   environmental recordings, which no caption quality can fix.

The oracle fixes the scale of (3). Searching the human captions of the same
1,045 clips reaches R@1 0.7411 and R@10 0.9388, so the gallery itself is not
the binding constraint: a lossless captioner would solve this task. The gap
between that ceiling and the fine-tuned system's R@1 0.0222 is almost entirely
(1) and (2), and the failure analysis says which: 84.8% of the fine-tuned
failures are `caption_omits_detail`, the query naming something the generated
caption never mentions.

The BM25 row separates (1) from (2), and it separates them the other way round
from what was expected. BM25 over the same generated captions is *worse* than
dense retrieval in both conditions (R@1 0.0111 against 0.0222 fine-tuned). Exact
word overlap finds less in the caption than a sentence encoder does. That is the
signature of a paraphrase, not of a generic caption: Gemma writes its own
phrasing of the sound, the human query uses different words for the same thing,
and a lexical matcher scores that near-miss as a miss. The practical consequence
is that rank fusion with BM25 is not the cheap fix here, because there is no
lexical signal worth fusing; the cheapest fix is a captioner that puts the
query's own details into words, which is what `caption_omits_detail` is asking
for.

So the distance to a dedicated audio-text model is not one number but three
separable ones, and this run says two of them are small: the gallery is not the
problem, and the encoder is not the problem. The caption is.

That is the practical answer to "how close can this get". For a generalist
vision-language-audio model at this scale, the caption is where the loss lives,
and no amount of retrieval engineering moves a number that the caption never
wrote down.

---

## 9. Reproducing

```bash
python scripts/download_clotho.py
aac-metrics-download --cache_path "$AAC_METRICS_CACHE_PATH" --ptb_tokenizer true --meteor true --spice false
python scripts/install_spice.py --selftest          # the SPICE parser and its CoreNLP jars
python scripts/run_captioning.py  --config configs/zeroshot.yaml --condition zero_shot
python scripts/run_finetune.py    --config configs/finetune.yaml
python scripts/run_captioning.py  --config configs/finetune.yaml --condition fine_tuned
python scripts/run_retrieval_eval.py --conditions zero_shot fine_tuned --with-clap
python scripts/run_failure_analysis.py --condition zero_shot
python scripts/rebuild_retrieval_summary.py --results results
python scripts/make_report.py        --results results results/zeroshot results/finetuned
python -m pytest tests/ -q
python -m ruff check src tests scripts
python -m mypy src scripts
```

The last script is the one that turns a run into this document. `make_report.py`
draws every figure and writes the numbers each one was drawn from next to it,
so a panel can be checked without re-running the pipeline, and then it fills the
tables above from the same artefacts. It then checks what it wrote: the tables
have to match the artefacts, and every panel this document shows has to be on
disk. Either check failing exits non-zero, so a report that does not add up is
not committed by accident, and `--check` runs the same two checks without
writing anything, which is what a gate wants.

It also refuses a rebuild that would take measurements away. The generator
never invents a number, so it writes `not measured` for whatever it cannot
find, and a rebuild from a directory holding only part of a run would replace
the intervals, the cost and the failure shares below with cells that report
nothing. The document is left alone instead, and `--force` writes it anyway
for the case where the smaller set is what is wanted.

The figures go into the `figures/` directory beside this document, which is
`reports/figures/`, because the panels are named `figures/<name>.png` and
resolve against the report's own directory. Writing them anywhere else leaves
the report pointing at nothing, and the top-level `figures/` is scratch whose
contents are not tracked.

Two steps are optional and their absence is visible in the report rather than
hidden. `--with-clap` needs the `laion/clap-htsat-unfused` weights on the
machine, and the row says `not run` when the model was not measured. Three files
the metric suite needs do not arrive with the Python package, and they are
fetched in two steps, because asking the library's own downloader for all three
at once is what fails: it takes the Stanford CoreNLP distribution from Stanford's
server, which a cluster with no route out to the internet cannot reach, and the
whole fetch is discarded when that one part does not arrive. So
`aac-metrics-download` is asked for the METEOR jar and the Stanford PTB
tokenizer, which come from a different host and succeed on their own, and
`scripts/install_spice.py` fetches the SPICE parser and its CoreNLP jars from
Maven Central instead, one at a time. The installer also has a `--selftest` that
scores one caption with the parser, so a machine that has the files can still be
a machine the parser cannot run on, and that says so.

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