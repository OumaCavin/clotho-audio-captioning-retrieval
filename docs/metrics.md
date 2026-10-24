# Metrics

Two families, used for different jobs and with different failure modes.

---

## Retrieval metrics

### What is being measured

Under Protocol B, each of the 5,225 human captions is a query, and the correct
answer is the clip the caption was written for. Each query has exactly one
relevant item among 1,045 gallery entries.

### Recall at k

The fraction of queries whose correct clip appears in the top `k`.

```python
R@k = (1/Q) * sum_i [ rank_i <= k ]
```

Reported at k = 1, 5 and 10, matching the published literature so the numbers are
comparable.

### Average precision at k

With exactly one relevant item per query, average precision collapses to:

```
AP@K = 1/rank   if rank <= K
AP@K = 0        otherwise
```

**This is why mAP@10 is not R@10**, and the two should never be substituted for
one another. R@10 only asks whether the answer is in the top 10; mAP@10 also
rewards putting it at rank 1 over putting it at rank 10. On Clotho the gap is
large: the published CLAP + HTS-AT system reaches R@10 = 0.541 but mAP@10 = 0.21.

### Mean reciprocal rank

```
MRR = (1/Q) * sum_i [ 1/rank_i ]
```

Uncapped, so a single rank-1 retrieval on a hard query contributes a lot.

### Tie-breaking is pessimistic, and deliberately so

Floating-point similarities produce exact ties far more often than intuition
suggests, especially with normalised sentence embeddings where many caption pairs
are near-identical. The rank is computed by counting how many gallery items score
at or above the target:

```python
rank = np.sum(similarities >= target_scores[:, None], axis=1)
```

A tied distractor is therefore counted as being ranked *ahead* of the target: a
caption that scores identically against two clips does not earn a rank of one.
That is the pessimistic convention. It is stable and reproducible; the
alternative, using an argsort, would resolve identical scores differently on
different machines and turn a rounding artefact into a reported difference.

The cost is that reported recall is a slight *lower* bound relative to the
convention that awards rank one to a tied target. That is preferable to the
alternative, which would be an unreproducible number.

### File-level vs query-level reporting

`report_file_level` additionally reports the fraction of clips for which **all
five** captions retrieve correctly. It is a much harsher statistic and is useful
as a second view: a clip can have four easy queries and one impossible one, and
the query-level average hides that.

---

## Confidence intervals

### The resampling unit is the clip, not the query

Clotho ships five human captions per clip. Those five are written by different
people describing the same recording, so they are strongly correlated. Treating
5,225 queries as 5,225 independent draws produces intervals roughly **twice as
narrow** as the data supports.

Every interval is a percentile cluster bootstrap:

```python
bootstrap_ci(values, groups=query_clip_ids, n_resamples=10_000,
             confidence_level=0.95, seed=3407)
```

which resamples whole clips with replacement and moves all five of a clip's
queries together.

### The interval must describe the same statistic as the headline number

Each metric is bootstrapped from the same per-query quantity that produced the
point estimate. R@k is bootstrapped from the 0/1 indicator, mAP@K from `1/rank`
inside the cut-off, MRR from `1/rank` uncapped. Bootstrapping mAP@10 from the
R@10 indicator would give a valid-looking interval describing a different
quantity, which is the one mistake a results table hides completely. There is a
test asserting the bootstrapped vector's mean equals the metric module's headline.

### The comparison between conditions is paired

Zero-shot and fine-tuned are scored on the same clips, so the difference is
computed per clip and bootstrapped over the same clip resamples:

```
delta = fine_tuned_score - zero_shot_score   (per query, then per clip)
```

Pairing cancels the between-clip variance, which dominates the comparison. Two
separate intervals would be the wrong statistic even if they happened not to
overlap.

Read the paired interval, not the two individual ones. Overlapping individual
intervals do not mean the conditions are indistinguishable, and non-overlapping
ones are not by themselves proof either.

### Effect size

Cohen's `dz` (mean difference over the standard deviation of the differences) is
reported alongside the interval, so a small but precisely estimated difference
can be told apart from a large unmeasurable one. It uses the paired difference,
consistent with the bootstrap.

### Defaults

| Setting | Value |
|---|---|
| Resamples | 10,000 |
| Confidence level | 0.95 |
| Unit of resampling | `clip` |
| Seed | 3407 |

The seed is fixed so a reported interval is reproducible. The configuration
validator rejects fewer than 200 resamples, and rejects a `confidence_level`
outside (0, 1).

---

## Captioning metrics

Computed with `aac-metrics`, the reference implementation maintained by the Clotho
authors. The reason for using that package specifically rather than assembling
metrics individually is tokenisation consistency: applying the audio-captioning
convention consistently across BLEU, METEOR, ROUGE-L, CIDEr-D and SPICE is what
makes scores comparable to the published literature.

| Metric | What it rewards |
|---|---|
| BLEU-n | n-gram precision against the five references |
| METEOR | unigram matching with stemming and synonym expansion |
| ROUGE-L | longest common subsequence |
| CIDEr-D | TF-IDF weighted n-gram consensus across the five references |
| SPICE | scene-graph parse agreement |
| SPIDEr | mean of CIDEr-D and SPICE |
| BERTScore | contextual embedding similarity |

### Reference bands

Clotho evaluation split, from the published literature:

| Metric | Band |
|---|---|
| CIDEr | 0.55 - 0.65 |
| SPICE | 0.11 - 0.14 |
| METEOR | 0.25 - 0.28 |

A score above the band is worth investigating rather than celebrating: it usually
means a reference leak, not a better model.

### BERTScore must be rescaled

Raw BERTScore sits between **0.85 and 0.95 on Clotho for every model**, because
all Clotho captions share vocabulary and BERT finds them all roughly equally
similar. The raw number carries almost no signal, and reporting it raw would make
two very different systems look identical.

`bertscore_rescale_with_baseline: true` reports the rescaled form, where 0 means
"no better than the baseline rescorer" and 1 means "perfect". This is the only
form in which a difference between the two conditions means anything.

### SPICE needs a JDK, and its absence is not an error

SPICE shells out to a Java parser. Without a JDK it is skipped with a warning
rather than failing the run, because a missing optional metric should not
discard an otherwise complete evaluation.

`check_spice_prerequisites()` answers that question through
`clotho_retrieval.metrics.java_runtime`, which asks the metric library's own
check rather than parsing a version string here. The library accepts a JVM
whose major version is between 8 and 13, and it knows both version schemes,
the `1.8` one of Java 8 and the `11` one of every release after it. The
setup script asks the same module, so the runtime it installs and the runtime
the metric stage accepts cannot be two different things.

### Out-of-range scores are flagged, not suppressed

`flag_out_of_range()` compares each score against the published band above and
logs a warning when it falls outside. A score that is implausibly high is a
signal to check for leakage, so it is surfaced rather than hidden.

---

## Failure categories

Retrieval failures are assigned to one of six categories from measurable signals,
not by reading captions by hand. Each category implies a different remedy, which
is what makes the breakdown actionable rather than descriptive.

| Category | Detected by | Remedy |
|---|---|---|
| `lexical_mismatch` | BM25 rank far better than the dense rank | fuse rankings, or add a cross-encoder |
| `caption_omits_detail` | query terms absent from the generated caption | richer captions, or several per clip |
| `ambiguous_gallery` | a distractor matches on independent evidence | not a captioner defect |
| `caption_too_generic` | low caption specificity score | fine-tune on the target vocabulary |
| `gallery_confusion` | retrieved clip shares the same sound source | fine-grained acoustic discrimination |
| `wrong_audio_content` | retrieved clip's caption disagrees with the query | check preprocessing and grounding |

The two margins that drive the classification are the **dense score margin** (how
much better the wrong clip scored than the right one) and the **lexical rescue
rate** (how far BM25 would have moved the query up). A query that BM25 would have
ranked highly is a different problem from one that no text system ranks highly,
and the remedy is different in each case.

The most useful diagnostic in the whole analysis is the `lexical_mismatch` share,
because it separates "the caption lost the information" from "the sentence
encoder did not read the information that was there". The first needs a better
captioner; the second needs a re-ranker, which is far cheaper.