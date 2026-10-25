"""Audio captioning metrics for Clotho.

``aac-metrics`` is the primary implementation. It is maintained by the Clotho
authors and applies one consistent tokenisation convention across BLEU,
METEOR, ROUGE-L, CIDEr-D and SPICE. Using one implementation matters more than it
sounds: cross-paper Clotho scores are frequently incomparable because the
systems tokenise differently, and the tokenisation choice moves BLEU-4 by more
than most modelling changes do.

The suite exposes one function per metric and a single ``evaluate`` entry
point that returns a corpus score and a per-sentence score for each metric it
was asked for. Each metric is called separately here, for three reasons:

* METEOR and SPICE shell out to Java programs that need their own jar files.
  Asking for them together with BLEU means one missing jar takes the whole
  call down, and the captioning scores for the other conditions are lost with
  it. Calling them one at a time turns a missing jar into one skipped metric
  with a recorded reason.
* The tokenisation is the expensive part. It is done once and reused, so
  calling the metrics one at a time costs the same as calling them together.
* SPIDEr is the mean of CIDEr-D and SPICE. Deriving it from the two scores
  that were actually computed keeps a missing SPICE jar from taking CIDEr-D
  down with it, and it is the same definition the reference suite uses.

Two practical cautions carried into this module:

* SPICE shells out to the Stanford Scene Graph Parser and needs a JVM. When
  the JVM is unavailable the metric is skipped and recorded as such, rather
  than silently substituted with SPIDEr-FL, which is a different quantity on
  a different scale.
* Raw BERTScore on Clotho sits around 0.85 to 0.95 for essentially any model,
  because five annotators describing one recording share most of their
  vocabulary. Baseline rescaling is therefore on by default; without it the
  number carries almost no signal.

The tokenisation convention is recorded in ``implementations`` on every run.
A number computed on whitespace tokenisation is not comparable with the
published Clotho results, and the reader has to be able to tell the two
apart without reading the source.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ..constants import BERTSCORE_MODEL
from ..hub import ModelUnavailable, load_with_hub_guidance
from . import java_runtime
from .bertscore_compat import prepare_bert_score_tokenizer
from .spice_install import metric_cache_path

logger = logging.getLogger(__name__)


#: The aac-metrics metric identifiers, mapped to the names this project reports.
#:
#: The reference suite returns each score under the identifier it was asked
#: for, so the mapping is a rename rather than a translation. SPIDEr is not
#: in the list: it is derived from CIDEr-D and SPICE below, exactly as the
#: reference suite derives it, and deriving it here means a missing SPICE
#: jar does not cost the CIDEr-D score as well.
AAC_METRIC_NAMES: dict[str, str] = {
    "bleu_1": "BLEU1",
    "bleu_2": "BLEU2",
    "bleu_3": "BLEU3",
    "bleu_4": "BLEU4",
    "rouge_l": "ROUGE_L",
    "meteor": "METEOR",
    "cider_d": "CIDEr",
    "spice": "SPICE",
}

#: The metrics that need a Java runtime and a jar file of their own.
JAVA_METRICS = ("METEOR", "SPICE")

#: How the jar each Java metric needs is installed, and where it goes.
#:
#: The parser and the METEOR jar come from different places, so a metric that
#: was skipped for a missing jar is told which command puts that jar where
#: the library will look for it. The command names the directory, because the
#: directory is the part that is easy to get wrong: the library's downloader
#: writes to one place and the run looks in another when the environment
#: variable is not exported.
#:
#: The SPICE parser is fetched by this project's own installer rather than by
#: the library's downloader, because the library fetches the Stanford CoreNLP
#: distribution as one archive from Stanford's server, and a cluster with no
#: route out to the internet cannot reach it. The installer takes the same
#: CoreNLP jars from Maven Central instead, one at a time.
#:
#: The library's downloader is still the right tool for METEOR, and it is asked
#: for the PTB tokenizer at the same time, because the two arrive the same way
#: and the tokeniser's absence is the quieter failure of the two: without it the
#: suite falls back to whitespace tokenisation and every score moves while
#: nothing is reported as broken. SPICE is turned off in the same command
#: because asking for it there is what takes the whole fetch down.
JAR_INSTALL_COMMANDS = {
    "SPICE": "python scripts/install_spice.py --cache-path {cache_path}",
    "METEOR": (
        "aac-metrics-download --cache_path {cache_path} "
        "--ptb_tokenizer true --meteor true --spice false"
    ),
}

#: What to tell the reader when a metric could not be computed.
INSTALL_HINT = (
    "pip install --no-deps 'aac-metrics>=0.5.5' 'msclap~=1.3.3' "
    "'pythonwrench>=0.4.3,<0.5.0'"
)


@dataclass
class CaptionMetrics:
    """Captioning scores for one condition on one split."""

    condition: str
    split: str
    n_clips: int
    metrics: dict[str, float] = field(default_factory=dict)
    #: Metrics that could not be computed, with the reason.
    skipped: dict[str, str] = field(default_factory=dict)
    #: Package versions, since Clotho scores are not comparable across them.
    implementations: dict[str, str] = field(default_factory=dict)
    #: The per-sentence scores, keyed by clip. They are what the per-clip
    #: analysis and the caption-versus-retrieval correlation need, and they
    #: are the only way to reproduce a figure from the numbers rather than
    #: from the run that produced them.
    per_clip: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {"condition": self.condition, "split": self.split, "n_clips": self.n_clips}
        for key, value in self.metrics.items():
            row[key] = round(value, 4)
        return row


def _import_aac_metrics() -> tuple[Any | None, str]:
    """Import the reference metric suite, or explain why it is unavailable.

    The import is deliberately written as ``import aac_metrics`` followed by
    an attribute lookup rather than as ``from aac_metrics import ...``. The
    package sets ``__name__ = "aac-metrics"`` in its ``__init__.py``, so when
    a ``from`` import cannot find the name it asked for, the import machinery
    falls back to importing it as a submodule, builds the dotted name from
    ``module.__name__``, and fails on the parent: the error then reads
    ``No module named 'aac-metrics'`` even though the package is installed
    and importable, and the real problem is the name that was asked for.
    Looking the attribute up by hand keeps that trap out of the log.

    Returns:
        The module and its version, or ``(None, reason)``.
    """
    try:
        from importlib.metadata import version

        import aac_metrics
    except Exception as exc:  # pragma: no cover - depends on optional install
        logger.warning(
            "aac-metrics could not be imported (%s). Falling back to torchmetrics. "
            "Install it with: %s",
            exc,
            INSTALL_HINT,
        )
        return None, str(exc)

    if not hasattr(aac_metrics, "evaluate"):
        message = (
            "aac-metrics is installed but exposes no 'evaluate' function, so this "
            "version cannot be used. Install a newer one with: " + INSTALL_HINT
        )
        logger.warning(message)
        return None, message

    try:
        return aac_metrics, version("aac-metrics")
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not read the aac-metrics version: %s", exc)
        return aac_metrics, "unknown"


def check_spice_prerequisites() -> tuple[bool, str]:
    """Report whether the Java metrics can run, and what to install if not.

    SPICE and METEOR need a JVM that the metric library accepts, which is a
    Java 8 to 13 runtime, and the Stanford CoreNLP jar. The most common
    failure in a fresh environment is not a missing package but a present JDK
    with the wrong major version.

    The question is asked through
    :mod:`clotho_retrieval.metrics.java_runtime`, which asks the metric
    library's own check. The library keeps the acceptable range in one place
    and knows both version schemes, so parsing a version string here would be a
    second definition of the same rule, and the two would eventually disagree.
    """
    try:
        found = java_runtime.resolve(None)
    except java_runtime.Undecidable as exc:
        return False, (
            f"The metric suite could not be imported, so no Java runtime could be "
            f"judged: {exc}"
        )
    if found is None:
        return False, (
            "SPICE needs a JVM the metric suite accepts, which is Java 8 to 13. "
            "Install OpenJDK 11 and set AAC_METRICS_JAVA_PATH to the java executable."
        )
    path, _home = found
    return True, f"The metric suite accepts the Java runtime at {path}."


def _prepare_corpus(
    candidates: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
) -> tuple[list[str], list[list[str]]]:
    """Build the parallel candidate and reference lists the metric suite wants.

    Clotho ships five captions per clip, so every candidate is scored against
    all five references for that clip. This is the standard 1-to-5 scoring
    setup; scoring a candidate against only one reference would make the
    numbers incomparable with the published literature.
    """
    flat_candidates: list[str] = []
    flat_references: list[list[str]] = []
    for key, candidate in candidates.items():
        refs = list(references.get(key, []))
        if not refs:
            raise KeyError(f"No references for key {key!r}")
        flat_candidates.append(candidate)
        flat_references.append(refs)
    return flat_candidates, flat_references


def _load_ptb_tokeniser(
    *,
    java_path: str | None,
    tmp_path: str | None,
    cache_path: str | None,
) -> Callable[[list[str]], list[str]] | None:
    """A Stanford PTB tokeniser, or None when it cannot be used.

    The reference suite tokenises with the Stanford CoreNLP PTB tokenizer,
    and that is the convention the published Clotho numbers were produced
    with. The tokenizer is a Java program, so each call costs a JVM
    start-up; the sentences are tokenised once here and the result is reused
    for every metric.

    None is returned when the jar or the JVM is missing. The caller then
    falls back to whitespace tokenisation and records that, because a number
    computed the other way is still a number and hiding it would be worse
    than reporting it.
    """
    try:
        from aac_metrics.utils.tokenization import preprocess_mono_sents
    except Exception as exc:  # pragma: no cover - depends on optional install
        logger.warning("aac-metrics tokenisation is unavailable (%s).", exc)
        return None

    cache: dict[str, str] = {}

    def tokenise(sentences: list[str]) -> list[str]:
        missing = [sentence for sentence in sentences if sentence not in cache]
        if missing:
            tokenised = preprocess_mono_sents(
                missing,
                cache_path=cache_path,
                java_path=java_path,
                tmp_path=tmp_path,
            )
            cache.update(zip(missing, tokenised, strict=True))
        return [cache[sentence] for sentence in sentences]

    # Prove the jar and the JVM work before the metrics start, so a missing
    # jar is one warning rather than one failure per metric.
    try:
        tokenise(["a probe sentence"])
    except Exception as exc:
        logger.warning(
            "The Stanford PTB tokenizer is unavailable (%s). The metrics will run on "
            "whitespace tokenisation, which is not the convention the published "
            "Clotho numbers were produced with.",
            exc,
        )
        return None
    return tokenise


def _reference_convention(references: Mapping[str, Sequence[str]]) -> str:
    """How many references each clip was scored against, as a string.

    The literature scores one candidate against five references per clip, so
    a number produced that way is not comparable with one produced against
    one. The count travels with the numbers.
    """
    counts = {len(refs) for refs in references.values()}
    return str(sorted(counts)[0]) if len(counts) == 1 else "variable"


def compute_caption_metrics(
    candidates: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    *,
    condition: str = "model",
    split: str = "evaluation",
    use_aac_metrics: bool = True,
    spice_java_path: str | None = None,
    bertscore_model: str = BERTSCORE_MODEL,
    bertscore_rescale_with_baseline: bool = True,
    bertscore_batch_size: int = 32,
    bertscore_lang: str = "en",
    skip_spice: bool = False,
    spice_cache_path: str | None = None,
    spice_tmp_path: str | None = None,
) -> CaptionMetrics:
    """Score generated captions against the five human captions per clip.

    Args:
        candidates: Generated caption per clip key.
        references: The five human captions per clip key.
        condition: Label for this condition in the results table.
        split: Which split the captions came from.
        use_aac_metrics: Use the reference ``aac-metrics`` suite. When False,
            a ``torchmetrics`` fallback provides BLEU and ROUGE only, and the
            result records which metrics were unavailable.
        spice_java_path: Path to the ``java`` executable. METEOR needs it as
            much as SPICE does, so it is used for both.
        bertscore_model: Checkpoint for BERTScore.
        bertscore_rescale_with_baseline: Subtract the baseline rescale.
        bertscore_batch_size: BERTScore batch size.
        bertscore_lang: Language of the captions, which is how bert-score
            finds the baseline file it rescales against.
        skip_spice: Force SPICE and SPIDEr off.
        spice_cache_path: Where the metric jars live. Defaults to the
            ``AAC_METRICS_CACHE_PATH`` the reference suite reads.
        spice_tmp_path: Where the Java programs may write. Defaults to the
            ``AAC_METRICS_TMP_PATH`` the reference suite reads.

    Returns:
        A :class:`CaptionMetrics` with a ``skipped`` map for anything that
        could not be computed.
    """
    import os

    if not candidates:
        raise ValueError("compute_caption_metrics() requires at least one candidate.")

    # The reference library looks for its jar files in one directory, and it
    # resolves that directory in one order: the path it is handed, then
    # AAC_METRICS_CACHE_PATH, then ~/.cache. The run resolves it once, here,
    # and writes it into the environment, so that the metric stage, the
    # installer and the message a missing jar produces all name the same
    # directory. A parser installed by hand into one directory and looked for
    # in another is what left SPICE out of the last measured run, and the
    # report could not say which directory was at fault because the directory
    # was never recorded.
    cache_path = spice_cache_path or metric_cache_path()
    os.environ.setdefault("AAC_METRICS_CACHE_PATH", cache_path)

    result = CaptionMetrics(condition=condition, split=split, n_clips=len(candidates))
    result.implementations["references_per_clip"] = _reference_convention(references)
    result.implementations["metric_cache_path"] = cache_path

    if spice_java_path:
        os.environ.setdefault("AAC_METRICS_JAVA_PATH", spice_java_path)

    computed_aac = False
    if use_aac_metrics:
        aac_metrics, version = _import_aac_metrics()
        if aac_metrics is not None:
            result.implementations["aac-metrics"] = version
            computed_aac = _run_aac_metrics(
                aac_metrics,
                candidates,
                references,
                result,
                skip_spice=skip_spice,
                java_path=spice_java_path,
                cache_path=cache_path,
                tmp_path=spice_tmp_path,
            )

    if not computed_aac:
        _run_fallback_metrics(result, candidates, references)

    _add_bertscore(
        result,
        candidates,
        references,
        model=bertscore_model,
        rescale=bertscore_rescale_with_baseline,
        batch_size=bertscore_batch_size,
        lang=bertscore_lang,
    )
    _derive_spider(result)
    result.per_clip = _per_clip_metric_rows(candidates, references)
    return result


def _run_aac_metrics(
    aac_metrics: Any,
    candidates: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    result: CaptionMetrics,
    *,
    skip_spice: bool,
    java_path: str | None,
    cache_path: str | None,
    tmp_path: str | None,
) -> bool:
    """Evaluate the corpus with aac-metrics and fill in what succeeded."""
    # The function is reached as an attribute of the imported module rather
    # than through a ``from`` import. The package sets its own ``__name__`` to
    # ``aac-metrics``, and a ``from`` import that cannot find the name it
    # asked for falls back to importing it as a submodule, which then fails
    # on the parent and reports the suite as not installed.
    evaluate = aac_metrics.evaluate
    flat_candidates, flat_references = _prepare_corpus(candidates, references)
    result.implementations.setdefault(
        "references_per_clip", _reference_convention(references)
    )

    tokeniser = _load_ptb_tokeniser(
        java_path=java_path, tmp_path=tmp_path, cache_path=cache_path
    )
    if tokeniser is None:
        result.implementations["tokenisation"] = "whitespace"
        preprocess: Any = False
    else:
        result.implementations["tokenisation"] = "Stanford PTB"
        preprocess = tokeniser

    for aac_name, report_name in AAC_METRIC_NAMES.items():
        if report_name == "SPICE" and skip_spice:
            result.skipped["SPICE"] = "SPICE was disabled for this run."
            continue
        try:
            corpus_scores, _ = evaluate(
                flat_candidates,
                flat_references,
                preprocess=preprocess,
                metrics=[aac_name],
                java_path=java_path,
                cache_path=cache_path,
                tmp_path=tmp_path,
            )
            result.metrics[report_name] = float(corpus_scores[aac_name])
            result.implementations[f"{report_name}_implementation"] = "aac-metrics"
        except Exception as exc:  # one metric must not take the others with it
            reason = _describe_metric_failure(report_name, exc, cache_path)
            result.skipped[report_name] = reason
            result.implementations[f"{report_name}_implementation"] = "not computed"
            logger.warning("aac-metrics %s failed: %s", aac_name, exc)

    logger.info(
        "aac-metrics on %d clips: %s",
        len(flat_candidates),
        {key: round(value, 4) for key, value in result.metrics.items()},
    )
    return True


def _describe_metric_failure(
    name: str, exc: Exception, cache_path: str | None = None
) -> str:
    """A sentence that says what went wrong and what to do about it.

    A missing jar is the failure this run has to explain, and the explanation
    has to name the directory the metric looked in. The directory is the part
    that is easy to get wrong: the library's downloader writes to one place
    and the run looks in another when the environment variable is not
    exported, and a reader told only that "a jar is missing" has no way to
    tell which of the two is at fault.

    The command comes first, because the report prints this reason in a
    footnote and truncates it.
    """
    detail = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, FileNotFoundError):
        directory = cache_path or metric_cache_path()
        command = JAR_INSTALL_COMMANDS.get(name)
        if command is None:
            return (
                f"{detail}. The reference suite reads the files it needs from "
                f"{directory}; check that the directory holds them and that "
                "AAC_METRICS_CACHE_PATH points at it."
            )
        return (
            f"{name} needs a jar file that is not in {directory}. Install it with: "
            f"{command.format(cache_path=directory)}. The library's own downloader "
            "('aac-metrics-download') writes to the directory named by "
            "AAC_METRICS_CACHE_PATH, so export that variable to the same "
            f"directory first. The failure was: {detail}"
        )
    if name in JAVA_METRICS:
        return (
            f"{detail}. {name} runs on a Java 8 to 13 runtime; install OpenJDK 11 "
            "and set AAC_METRICS_JAVA_PATH to the java executable."
        )
    return detail


def _run_fallback_metrics(
    result: CaptionMetrics,
    candidates: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
) -> None:
    """Compute the metrics available without the reference suite."""
    from importlib.metadata import version

    import numpy as np
    from torchmetrics.text import BLEUScore, ROUGEScore

    result.implementations.setdefault("torchmetrics", version("torchmetrics"))
    result.implementations.setdefault("tokenisation", "torchmetrics default")

    flat_candidates, flat_references = _prepare_corpus(candidates, references)

    for n in (1, 2, 3, 4):
        try:
            bleu = BLEUScore(ngram_order=n)
            result.metrics[f"BLEU{n}"] = float(bleu(flat_candidates, flat_references))
        except Exception as exc:
            result.skipped[f"BLEU{n}"] = f"torchmetrics unavailable: {exc}"

    try:
        rouge = ROUGEScore(rouge_type="rougeL")
        scores = []
        for candidate, refs in zip(flat_candidates, flat_references, strict=False):
            scores.append(float(rouge(candidate, refs)))
        result.metrics["ROUGE_L"] = float(np.mean(scores))
    except Exception as exc:
        result.skipped["ROUGE_L"] = str(exc)

    for name in ("METEOR", "CIDEr", "SPICE"):
        result.skipped.setdefault(
            name,
            f"requires aac-metrics ({INSTALL_HINT})",
        )


def _add_bertscore(
    result: CaptionMetrics,
    candidates: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    *,
    model: str,
    rescale: bool,
    batch_size: int,
    lang: str = "en",
) -> None:
    """Add BERTScore F1 with the Clotho-appropriate settings."""
    try:
        from importlib.metadata import version

        import bert_score

        result.implementations.setdefault("bert-score", version("bert-score"))

        keys = list(candidates.keys())
        hyp = [candidates[k] for k in keys]
        # aac-metrics style: score against all five references and take the
        # best-matching one, which is the convention used on Clotho.
        refs: list[list[str]] = [list(references[k]) for k in keys]
        # The language is not optional. bert-score finds the baseline it
        # rescales against by language, and without one it raises rather than
        # scoring, so the metric dropped out of the report for a reason that
        # had nothing to do with the captions.
        #
        # The tokenizer is prepared for the transformers version in use while
        # the score runs. bert-score passes the tokenizer's own limit to the
        # encoder, and on transformers 5 a checkpoint whose configuration
        # names no limit is handed a placeholder of about 10**30, which the
        # tokenizer backend cannot represent. The score does not run at all
        # in that case, and the run reports a number that is missing for a
        # reason that has nothing to do with the captions.
        #
        # The tokenizer is also missing a method that transformers 5 removed
        # and that bert-score calls for an empty caption. The captioning
        # model returns an empty caption for a few clips of the evaluation
        # split, so that call is reached, and without the method the score
        # dies on the first of them.
        #
        # Both repairs are installed on every copy of bert-score's tokenizer
        # factory, because bert-score takes one copy per module and the
        # score reads the copy that belongs to it. A repair installed on any
        # single other copy leaves this one untouched, and the failure
        # stands.
        with prepare_bert_score_tokenizer(bert_score) as max_length:
            if max_length is not None:
                result.implementations["BERTScore_max_length"] = str(max_length)
            _, _, f1 = load_with_hub_guidance(
                lambda: bert_score.score(
                    hyp,
                    refs,
                    model_type=model,
                    rescale_with_baseline=rescale,
                    batch_size=batch_size,
                    lang=lang,
                ),
                model_id=model,
            )
        result.metrics["BERTScore_F1"] = float(f1.mean().item())
        result.implementations["BERTScore_model"] = model
        result.implementations["BERTScore_rescaled"] = str(rescale)
        result.implementations["BERTScore_lang"] = lang
    except ModelUnavailable:
        # A checkpoint that cannot be loaded is not a metric that is
        # unavailable, and recording it as one would quietly change the
        # contents of the report: the table would show BERTScore as "not
        # computed" for a reason that has nothing to do with the metric
        # itself, and the run would look complete.
        raise
    except Exception as exc:
        result.skipped["BERTScore_F1"] = _describe_bertscore_failure(exc)


def _describe_bertscore_failure(exc: Exception) -> str:
    """What went wrong with BERTScore, and what to do about it.

    Neither failure this run hit was a missing package. The first was an
    overflow: the tokenizer was given a maximum length of about 10**30, which
    does not fit the 32-bit length the tokenizer backend takes. The second was
    a method that transformers 5 removed from the tokenizers and that
    ``bert-score`` calls for an empty caption. In both cases the packages were
    installed all along, so a message that says to install them sends the
    reader after the wrong thing.
    """
    detail = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, OverflowError) or "int too big to convert" in str(exc):
        return (
            f"{detail}. The tokenizer was given a maximum length it cannot "
            "hold, which happens on transformers 5 for a checkpoint whose "
            "configuration names no limit of its own. The packages are "
            "installed; the length is what has to change."
        )
    if "build_inputs_with_special_tokens" in str(exc):
        return (
            f"{detail}. The tokenizer lost a method that transformers 5 "
            "removed and that bert-score calls for an empty caption, which "
            "the captioning model produces for a few clips of the evaluation "
            "split. The packages are installed; the method is what has to "
            "come back."
        )
    return (
        f"{detail}. Install with: pip install 'bert-score>=0.3.13' 'nltk>=3.8.1'"
    )


def _derive_spider(result: CaptionMetrics) -> None:
    """Compute SPIDEr as the mean of CIDEr-D and SPICE.

    SPIDEr-FL, which also appears in the literature, is a different quantity
    on a different scale and is never substituted for SPIDEr here.
    """
    cider = result.metrics.get("CIDEr")
    spice = result.metrics.get("SPICE")
    if cider is None or spice is None:
        if "SPICE" in result.skipped or "CIDEr" in result.skipped:
            result.skipped["SPIDEr"] = "requires both CIDEr and SPICE"
        return
    result.metrics["SPIDEr"] = (cider + spice) / 2.0


def _per_clip_metric_rows(
    candidates: Mapping[str, str], references: Mapping[str, Sequence[str]]
) -> dict[str, dict[str, float]]:
    """Per-clip BLEU-4 and caption length, for correlating quality with rank.

    The failure analysis needs per-clip values rather than a single corpus
    score, so that good captions can be contrasted against retrieval failures
    on the same clips.

    The caption length is always recorded. The BLEU-4 needs NLTK, and NLTK is
    a metric dependency rather than a modelling one, so a missing NLTK leaves
    the length in place and the BLEU out rather than failing the run: the
    captioning scores are the deliverable and a missing optional dependency
    must not cost them.
    """
    rows: dict[str, dict[str, float]] = {
        key: {"caption_words": float(len(caption.lower().split()))}
        for key, caption in candidates.items()
    }

    try:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    except Exception as exc:  # noqa: BLE001 - the optional dependency is reported
        logger.warning("Per-clip BLEU-4 was not computed (%s).", exc)
        return rows

    smoothing = SmoothingFunction().method1
    for key, candidate in candidates.items():
        refs = list(references.get(key, ()))
        if not refs:
            continue
        tokenised_hyp = candidate.lower().split()
        tokenised_refs = [reference.lower().split() for reference in refs]
        rows[key]["BLEU4"] = float(
            sentence_bleu(
                tokenised_refs,
                tokenised_hyp,
                weights=(0.25,) * 4,
                smoothing_function=smoothing,
            )
        )
    return rows


def per_clip_metrics(
    candidates: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, float]]:
    """Per-clip BLEU-4 and caption length, for correlating caption quality with rank.

    The failure analysis needs per-clip values rather than a single corpus
    score, so that good captions can be contrasted against retrieval failures
    on the same clips.
    """
    return _per_clip_metric_rows(candidates, references)


def expected_score_ranges() -> dict[str, tuple[float, float]]:
    """Published score bands on Clotho, for sanity-checking a run.

    These are reference ranges from the literature for a standard 1-to-5
    captioning setup. A result outside them usually indicates a pipeline bug
    rather than a novel model, so they are surfaced in the report next to the
    measured numbers.
    """
    return {
        "BLEU1": (0.30, 0.65),
        "BLEU2": (0.08, 0.45),
        "BLEU4": (0.00, 0.19),
        "METEOR": (0.06, 0.20),
        "ROUGE_L": (0.25, 0.46),
        "CIDEr": (0.01, 0.55),
        "SPICE": (0.00, 0.15),
        "SPIDEr": (0.01, 0.33),
    }


def flag_out_of_range(metrics: Mapping[str, float]) -> dict[str, str]:
    """Flag metrics outside their published band, to catch pipeline bugs."""
    flags: dict[str, str] = {}
    ranges = expected_score_ranges()
    for name, (low, high) in ranges.items():
        value = metrics.get(name)
        if value is None:
            continue
        if value < low or value > high:
            direction = "below" if value < low else "above"
            flags[name] = (
                f"{value:.4f} is {direction} the published Clotho range "
                f"[{low:.2f}, {high:.2f}]; check tokenisation and reference alignment"
            )
    return flags
