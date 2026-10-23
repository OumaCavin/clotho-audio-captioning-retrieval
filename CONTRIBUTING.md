# Contributing

## Before you open a pull request

Run the three checks. They need no GPU and no dataset.

```bash
python -m pytest tests/ -q
python -m ruff check src tests scripts
python -m mypy src scripts
```

The type check is not optional, and it is there because of what it found.
The fine-tune stage on the cluster died with:

```
AttributeError: 'AudioCaptionCollator' object has no attribute '_tokenizer'
```

`mypy` had reported that exact line before the job was submitted:

```
error: "AudioCaptionCollator" has no attribute "_tokenizer"; maybe "tokenizer"?
```

The finding was on screen and it was dismissed as pre-existing noise rather
than acted on, because the type check was a dev dependency and not one of
the gates. It is a gate now, and it is clean, so a clean run is the baseline
rather than an aspiration.

A second crash was waiting behind it. The fine-tune script printed
`outcome.final_loss`, `outcome.wall_clock_s` and `outcome.cost_usd`, none of
which the outcome object has, so it would have killed the stage *after* the
training had finished. `mypy` flagged all three as well.

Neither was caught by the test suite, because the collator had no test at all
and the script's test used a hand-written stand-in for the outcome object,
carrying the three attribute names that do not exist. A stand-in only knows
what its author thought of, so it hides exactly the mismatch it was standing
in for. Use the real object in a test.

The third finding was not a crash at all. When the cluster moved to a newer
release of transformers, the type check reported on a line that is obviously
right at runtime:

```
error: Argument 1 to "__call__" of "_Wrapped" has incompatible type "str | None"; expected "PreTrainedModel"
```

That is `model.to(device).eval()`, and it was the *library* that had broken
the signature. Transformers decorates `PreTrainedModel.to` with
`functools.wraps`, and the decorator leaves the method typed as the
decorator's own signature instead of the one it wraps, so a type checker
reads the call as one whose first argument must be a model. `reveal_type`
names the culprit outright:

```
Revealed type is "functools._Wrapped[[self: _RWrapped, device: str | torch._C.device | int | None =, ...], ...]"
```

So the finding was true and the code was right, which is the awkward case: the
answer is not to cast the call away but to ask who owns the signature. The
library owns it, the library is free to change it, and this repository moves
the model through a parameter typed `Any` so that the checker is never asked
about a signature that is not ours to fix.
`tests/test_retrieval_encoders.py` covers the behaviour with a real module.

All three findings point the same way. The type check earns its place by
finding things that are true, and a finding that looks wrong is usually a
question about who owns the code rather than a reason to switch the check off.

## Commit messages

Conventional Commits, human-readable description:

```
<type>(<scope>): <description>
```

Types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`.
Scopes: `data`, `captioning`, `finetune`, `retrieval`, `metrics`, `analysis`,
`notebook`, `docs`, `scripts`, `configs`.

```
feat(retrieval): add reciprocal rank fusion for the dense and bm25 systems
fix(metrics): count tied distractors as ranked ahead of the target
docs(datasets): document the latin-1 decoding of the metadata CSVs
```

Write the description as a claim about what changed, not a category. If the
change is not obvious from the subject line, the body should say why.

## Style

- English only, in code, comments, documentation and commit messages.
- Every non-obvious constant carries a comment saying what breaks if it changes.
  Several of them look like magic numbers until you know that, for instance,
  that the audio resampling method is load-bearing for caption quality.
- Docstrings explain *why*, not *what*. The signature already says what.
- No silent degradation. If a metric, a model or a step is unavailable, warn
  loudly rather than returning a plausible substitute.

That last point is the project's central discipline. Most of the documented
failure modes in `docs/setup.md` produce no exception; they produce a wrong
number. Code that fails should say so.

## Adding a metric

1. Put it in `src/clotho_retrieval/metrics/`, next to its siblings.
2. Add a test that pins a value by hand, computed from a fixture small enough to
   verify by eye.
3. If it is bootstrapped, bootstrap it from the same per-query quantity that
   produces the headline number. Bootstrapping a different statistic gives an
   interval that describes the wrong quantity, and nothing in the output says so.
4. If it has a published reference band, add it to `flag_out_of_range()`.

## Adding a failure category

1. Add it to the `FailureCategory` enum with its description and remedy.
2. Give it a detection rule based on measurable signals. A category that requires
   reading captions by hand is not reproducible.
3. Make the categories mutually exclusive and exhaustive. A failure that falls
   through to no category is a silent failure.
4. Add a fixture to `tests/test_failures.py` that triggers exactly that category.

## Protocol changes

If you change the retrieval protocol, say so loudly and record it in every result
file. Protocol A and Protocol B scores are not comparable, and confusing them is
the easiest way in this project to produce a plausible-looking wrong number.

## Data and model artefacts

Never commit `data/`, `runs/`, `results/` or model weights. Everything under
those paths is reproducible from `scripts/download_clotho.py` and the training
scripts. If a result belongs in the repository it goes under `reports/`.

## Large or GPU-costing changes

Open an issue first if a change needs a multi-hour GPU run or would restart
fine-tuning. A discussion is cheaper than a pull request nobody can evaluate.

## Contact

Cavin Otieno (<cavin.otieno012@gmail.com>), Gayanukaa.