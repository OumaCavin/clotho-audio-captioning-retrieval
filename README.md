# Text-to-audio retrieval built on audio captioning with Gemma 4 E2B

How close can a caption-based pipeline get to dedicated audio-text retrieval,
when the captioner is a small generalist vision-language model fine-tuned on a
few thousand audio-caption pairs?

The experiment: Gemma 4 E2B captions every clip in the Clotho v2.1 evaluation
split. Those generated captions become the gallery. A written query is one of the
five human captions of a clip, and the system retrieves that clip from 1,044
distractors. The whole pipeline runs twice, with and without a LoRA adapter, and
the two arms differ in nothing but the weights.

| | |
|---|---|
| Dataset | Clotho v2.1, 1,045 evaluation clips, 5 human captions each |
| Model | `google/gemma-4-E2B-it` (2.3B effective params, audio + vision + text) |
| Query set | 5,225 human captions over a 1,045-clip gallery |
| Conditions | zero-shot vs LoRA fine-tuned on the development split |
| Intervals | percentile cluster bootstrap, resampling **clips**, paired for the contrast |

**Authors:** Cavin Otieno, Gayanukaa

---

## What is here

```
configs/        three run configurations: default, zeroshot, finetune
scripts/        one entry point per stage
src/            the library: data, captioning, finetuning, retrieval, metrics, analysis
notebooks/      the end-to-end Colab notebook
docs/           setup, dataset and metrics notes
reports/        the report
tests/          the suite that covers the parts that fail quietly
```

| Document | What it covers |
|---|---|
| [`reports/report.md`](reports/report.md) | The report: method, results with confidence intervals, compute cost per stage, failure analysis |
| [`docs/setup.md`](docs/setup.md) | Installing, hardware sizing, the version floors that are requirements, and the silent failure modes |
| [`docs/datasets.md`](docs/datasets.md) | Where Clotho comes from, and the six properties of the released files that break naive loaders |
| [`docs/metrics.md`](docs/metrics.md) | Retrieval and captioning metrics, the resampling unit, and why mAP@10 is not R@10 |
| [`docs/chui.md`](docs/chui.md) | Running the pipeline on the KENET CHUI Slurm cluster: the setup script, the batch job, and the dependency conflict that breaks a plain install |

---

## Running it

### On the KENET CHUI cluster

```bash
git clone https://github.com/OumaCavin/clotho-audio-captioning-retrieval.git
cd clotho-audio-captioning-retrieval
chmod +x setup_chui.sh run_pipeline_chui.sh
./setup_chui.sh          # builds the environment in scratch
sbatch run_pipeline_chui.sh
```

`setup_chui.sh` creates a dedicated conda environment, installs the
dependency stack, and redirects every cache into the scratch filesystem.
`run_pipeline_chui.sh` runs the eight stages as a resumable Slurm job. See
[`docs/chui.md`](docs/chui.md) for the full manual.

### Colab

Open `notebooks/clotho_audio_captioning_retrieval.ipynb`, set a GPU runtime, and
run top to bottom. Set `FAST_MODE = True` in the first cell for a roughly
40-minute subset rehearsal before committing GPU hours.

Every stage writes its artefact before the next begins, so a disconnect costs
one stage rather than the whole run.

### Locally

```bash
pip install -e ".[gpu,retrieval,metrics,dev]"
python scripts/download_clotho.py
python scripts/run_captioning.py  --config configs/zeroshot.yaml --condition zero_shot
python scripts/run_finetune.py    --config configs/finetune.yaml
python scripts/run_captioning.py  --config configs/finetune.yaml --condition fine_tuned
python scripts/run_retrieval_eval.py --conditions zero_shot fine_tuned --with-clap
python scripts/run_failure_analysis.py --condition zero_shot
python scripts/make_figures.py
```

Clotho is open access from Zenodo (record 4783391). No account, no licence
click-through, about 7 GiB.

---

## Three things worth knowing before you read a number

**The protocol decides the score.** Protocol B uses the whole split as the
gallery and all five captions as queries. Protocol A (DCASE) uses a disjoint
1,000-clip gallery. A system can move by a factor of five purely by choosing the
gallery. Every result file records its protocol and split.

**The queries are correlated.** Five captions describe the same clip, so the
5,225 queries are not 5,225 independent draws. Intervals here are a cluster
bootstrap that resamples whole clips; resampling queries individually gives
intervals roughly twice as narrow as the data supports.

**Raw BERTScore is meaningless on Clotho.** It sits between 0.85 and 0.95 for
every model because all captions share vocabulary. Only the rescaled form
separates two systems.

---

## The parts that fail quietly

This setup has several documented failure modes that raise no error. Each is
caught by an assertion rather than left to produce a plausible wrong number:

| Symptom | Cause | Where it is caught |
|---|---|---|
| Captions unrelated to the audio, training loss near 2-3 | `processor.save_pretrained()` strips the feature extractor, so audio tokens are dropped | `verify_processor()` raises at load |
| Generated captions ignore the clip entirely | `SFTTrainer` drops the audio columns | `remove_unused_columns: false`, plus the initial-loss sanity check |
| Corrupted attention during training | `use_cache=False` with gradient checkpointing | set explicitly in the trainer |
| LoRA save unusable | DeepSpeed ZeRO-3 scatters the adapter shards | documented; do not use ZeRO-3 here |
| fp16 overflow on a T4 | narrow range | `bfloat16` on every GPU |
| Scores look plausible, gallery is wrong | Protocol A numbers quoted as Protocol B | protocol string recorded in every result file |

---

## Tests

```bash
python -m pytest tests/ -q
```

No GPU and no dataset required. The suite covers the parts that fail without
raising: the Clotho parsers against the quirks of the real files, audio
resampling, rank tie-breaking, the cluster bootstrap, the failure categories and
the figure renderers.

---

## Status

The code, protocol and analysis are complete. The measured tables in the report
are marked *pending GPU run*, because the development environment had no
accelerator. Published reference figures are given alongside them so the scale is
not in doubt. No number is estimated or filled in by hand.

## License

MIT. See [LICENSE](LICENSE).