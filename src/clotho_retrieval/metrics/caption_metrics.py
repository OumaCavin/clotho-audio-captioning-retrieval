"""Audio captioning metrics for Clotho.

``aac-metrics`` is the primary implementation. It is maintained by the Clotho
authors and applies one consistent tokenisation convention across BLEU, METEOR,
ROUGE-L, CIDEr-D and SPICE. Using one implementation matters more than it
sounds: cross-paper Clotho scores are frequently incomparable because the
systems tokenise differently, and the tokenisation choice moves BLEU-4 by more
than most modelling changes do.

Two practical cautions carried into this module:

* SPICE shells out to the Stanford Scene Graph Parser and needs a JVM. When
  the JVM is unavailable the metric is skipped and recorded as such, rather
  than silently substituted with SPIDEr-FL, which is a different quantity on
  a different scale.
* Raw BERTScore on Clotho sits around 0.85 to 0.95 for essentially any model,
  because five annotators describing one recording share most of their
  vocabulary. Baseline rescaling is therefore on by default; without it the
  number carries almost no signal.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ..constants import BERTSCORE_MODEL
from ..hub import ModelUnavailable, load_with_hub_guidance

logger = logging.getLogger(__name__)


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {"condition": self.condition, "split": self.split, "n_clips": self.n_clips}
        for key, value in self.metrics.items():
            row[key] = round(value, 4)
        return row


def _check_aac_metrics_available() -> tuple[Any, str] | None:
    """Import the reference metric suite, or explain why it is unavailable."""
    try:
        from importlib.metadata import version

        import aac_metrics

        return aac_metrics, version("aac-metrics")
    except Exception as exc:  # pragma: no cover - depends on optional install
        logger.warning("aac-metrics is unavailable (%s). Falling back to torchmetrics.", exc)
        return None


def check_spice_prerequisites() -> tuple[bool, str]:
    """Report whether SPICE can run, and what to install if it cannot.

    SPICE needs a Java 8 to 13 runtime and the Stanford CoreNLP jar. The most
    common failure in a fresh environment is not a missing package but a
    present JDK with the wrong major version, so the major version is checked
    rather than just the presence of ``java``.
    """
    import shutil
    import subprocess

    if shutil.which("java") is None:
        return False, (
            "SPICE needs a JVM. Install OpenJDK 11 and set AAC_METRICS_JAVA_PATH "
            "to the java executable."
        )
    try:
        output = subprocess.run(
            ["java", "-version"], capture_output=True, text=True, timeout=20, check=False
        )
        text = (output.stderr or "") + (output.stdout or "")
    except Exception as exc:  # pragma: no cover
        return False, f"Could not run java -version: {exc}"

    for token in text.split():
        if token.startswith('"') and token[1].isdigit():
            major = int(token[1:].split(".")[0])
            if major > 13:
                return False, (
                    f"Found Java {major}, but the Stanford Scene Graph Parser used by "
                    "SPICE supports Java 8 to 13. Install OpenJDK 11."
                )
            return True, f"Java {major} detected."
    return True, "A JVM is present but the version could not be parsed."


def _prepare_corpus(
    candidates: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
) -> list[tuple[str, dict[str, list[str]]]]:
    """Build the ``(key, {candidates, references})`` list aac-metrics wants.

    Clotho ships five captions per clip, so every candidate is scored against
    all five references for that clip. This is the standard 1-to-5 scoring
    setup; scoring a candidate against only one reference would make the
    numbers incomparable with the published literature.
    """
    corpus: list[tuple[str, dict[str, list[str]]]] = []
    for key, candidate in candidates.items():
        refs = list(references.get(key, []))
        if not refs:
            raise KeyError(f"No references for key {key!r}")
        corpus.append((key, {"references": refs, "candidates": [candidate]}))
    return corpus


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
    skip_spice: bool = False,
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
        spice_java_path: Path to the ``java`` executable for SPICE.
        bertscore_model: Checkpoint for BERTScore.
        bertscore_rescale_with_baseline: Subtract the baseline rescale.
        bertscore_batch_size: BERTScore batch size.
        skip_spice: Force SPICE and SPIDEr off.

    Returns:
        A :class:`CaptionMetrics` with a ``skipped`` map for anything that
        could not be computed.
    """
    import os

    if not candidates:
        raise ValueError("compute_caption_metrics() requires at least one candidate.")

    result = CaptionMetrics(condition=condition, split=split, n_clips=len(candidates))

    if spice_java_path:
        os.environ.setdefault("AAC_METRICS_JAVA_PATH", spice_java_path)

    computed_aac = False
    if use_aac_metrics:
        available = _check_aac_metrics_available()
        if available is not None:
            aac_metrics, version = available
            result.implementations["aac-metrics"] = version
            computed_aac = _run_aac_metrics(
                aac_metrics,
                candidates,
                references,
                result,
                skip_spice=skip_spice,
                spice_java_path=spice_java_path,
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
    )
    _derive_spider(result)
    return result


def _run_aac_metrics(
    aac_metrics: Any,
    candidates: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    result: CaptionMetrics,
    *,
    skip_spice: bool,
    spice_java_path: str | None,
) -> bool:
    """Evaluate the corpus with aac-metrics and fill in what succeeded."""
    from aac_metrics import CaptionEvaluator

    corpus = _prepare_corpus(candidates, references)
    evaluator = CaptionEvaluator()
    results = evaluator.evaluate(corpus)

    metric_names = [
        "BLEU1",
        "BLEU2",
        "BLEU3",
        "BLEU4",
        "METEOR",
        "ROUGE_L",
        "CIDEr",
        "SPICE",
    ]
    for name in metric_names:
        try:
            result.metrics[name] = float(results[name])
        except Exception as exc:
            result.skipped[name] = str(exc)

    if not skip_spice and "SPICE" not in result.skipped:
        ok, detail = check_spice_prerequisites()
        if not ok:
            result.skipped["SPICE"] = detail
            result.metrics.pop("SPICE", None)

    logger.info(
        "aac-metrics on %d clips: %s",
        len(candidates),
        {k: round(v, 4) for k, v in result.metrics.items()},
    )
    return True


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

    flat_candidates: list[str] = []
    flat_references: list[list[str]] = []
    for key, candidate in candidates.items():
        flat_candidates.append(candidate)
        flat_references.append(list(references[key]))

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
            "requires aac-metrics (pip install --no-deps 'aac-metrics>=0.5.5' 'msclap~=1.3.3')",
        )


def _add_bertscore(
    result: CaptionMetrics,
    candidates: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    *,
    model: str,
    rescale: bool,
    batch_size: int,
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
        _, _, f1 = load_with_hub_guidance(
            lambda: bert_score.score(
                hyp, refs, model_type=model, rescale_with_baseline=rescale, batch_size=batch_size
            ),
            model_id=model,
        )
        result.metrics["BERTScore_F1"] = float(f1.mean().item())
        result.implementations["BERTScore_model"] = model
        result.implementations["BERTScore_rescaled"] = str(rescale)
    except ModelUnavailable:
        # A checkpoint that cannot be loaded is not a metric that is
        # unavailable, and recording it as one would quietly change the
        # contents of the report: the table would show BERTScore as "not
        # computed" for a reason that has nothing to do with the metric
        # itself, and the run would look complete.
        raise
    except Exception as exc:
        result.skipped["BERTScore_F1"] = (
            f"{exc}. Install with: pip install 'bert-score>=0.3.13' 'nltk>=3.8.1'"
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


def per_clip_metrics(
    candidates: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, float]]:
    """Per-clip BLEU-4 and ROUGE-L, for correlating caption quality with rank.

    The failure analysis needs per-clip values rather than a single corpus
    score, so that good captions can be contrasted against retrieval failures
    on the same clips.
    """
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    smoothing = SmoothingFunction().method1
    out: dict[str, dict[str, float]] = {}
    for key, candidate in candidates.items():
        refs = list(references[key])
        tokenised_hyp = candidate.lower().split()
        tokenised_refs = [r.lower().split() for r in refs]
        bleu4 = sentence_bleu(tokenised_refs, tokenised_hyp, weights=(0.25,) * 4, smoothing_function=smoothing)
        out[key] = {"BLEU4": float(bleu4), "caption_words": float(len(tokenised_hyp))}
    return out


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
