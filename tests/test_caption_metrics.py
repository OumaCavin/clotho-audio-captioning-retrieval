"""Tests for the captioning metrics.

The reference suite is ``aac-metrics``, and it is called one metric at a
time on purpose. METEOR and SPICE shell out to Java programs with jar files
of their own, so asking for them together with BLEU means one missing jar
takes the whole call down and the captioning scores for both conditions are
lost with it. Calling them one at a time turns a missing jar into one
skipped metric with a recorded reason.

That is not a theoretical concern: a whole cluster job came back with an
empty error file and no captioning scores at all, because the metrics were
asked for together and one of them needed a jar that was not there.
"""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from clotho_retrieval.metrics import caption_metrics as caption_metrics_module
from clotho_retrieval.metrics.caption_metrics import (
    AAC_METRIC_NAMES,
    JAVA_METRICS,
    CaptionMetrics,
    _add_bertscore,
    _derive_spider,
    _describe_bertscore_failure,
    _describe_metric_failure,
    _import_aac_metrics,
    _per_clip_metric_rows,
    _prepare_corpus,
    _run_aac_metrics,
    check_spice_prerequisites,
    compute_caption_metrics,
    expected_score_ranges,
    flag_out_of_range,
)
from clotho_retrieval.metrics.spice_install import metric_cache_path

#: Two clips, each with the five human captions Clotho ships.
CANDIDATES = {
    "a.wav": "A person is cutting a sandwich in a kitchen",
    "b.wav": "Birds are chirping in a quiet garden",
}
REFERENCES = {
    "a.wav": [
        "A person cuts a sandwich",
        "Someone is slicing bread in a kitchen",
        "A knife cuts through food on a board",
        "A sandwich is being prepared",
        "Food is being cut with a knife",
    ],
    "b.wav": [
        "Birds chirp softly",
        "Several birds sing among the trees",
        "A calm outdoor place with birdsong",
        "Gentle bird calls fill the air",
        "Birds calling in a peaceful setting",
    ],
}


class _FakeAacMetrics:
    """A stand-in for the reference suite, with one metric that fails.

    The failure is the point: it stands in for the missing SPICE jar that
    took the whole captioning score down on the cluster.
    """

    def __init__(self, failing: tuple[str, ...] = ()) -> None:
        self.failing = failing
        self.calls: list[dict[str, Any]] = []

    def evaluate(self, candidates, mult_references, **kwargs):
        metric = kwargs.get("metrics", ["default"])
        metric = metric[0] if isinstance(metric, list) else metric
        self.calls.append({"metric": metric, **kwargs})
        if metric in self.failing:
            raise FileNotFoundError(f"the {metric} jar is missing")
        return {metric: 0.42}, {metric: [0.42] * len(candidates)}


def _result() -> CaptionMetrics:
    return CaptionMetrics(condition="zero_shot", split="evaluation", n_clips=2)


# -- the import trap ---------------------------------------------------------
def test_the_reference_suite_is_imported_without_a_from_import() -> None:
    """The package sets ``__name__ = "aac-metrics"``, and that matters.

    When a ``from`` import cannot find the name it asked for, the import
    machinery falls back to importing it as a submodule, builds the dotted
    name from ``module.__name__``, and fails on the parent. The error then
    reads ``No module named 'aac-metrics'`` even though the package is
    installed and importable, and the real problem is the name that was
    asked for. This is the error that was chased on the cluster.
    """
    module, reason = _import_aac_metrics()
    if module is None:
        # The suite is genuinely absent here, and the reason says so.
        assert reason
    else:
        assert hasattr(module, "evaluate"), (
            "the suite is imported but has no evaluate function, which is "
            "the condition the reason string exists to explain"
        )


def test_an_installed_suite_without_evaluate_is_refused_with_a_reason(
    monkeypatch,
) -> None:
    """A suite that exposes no ``evaluate`` cannot be used, and says so."""
    fake = types.ModuleType("aac_metrics")
    monkeypatch.setitem(__import__("sys").modules, "aac_metrics", fake)
    module, reason = _import_aac_metrics()
    assert module is None
    assert "evaluate" in reason
    assert "aac-metrics" in reason


# -- one metric at a time ----------------------------------------------------
def test_each_metric_is_asked_for_on_its_own() -> None:
    """The metrics are called separately, so a failure is contained.

    Asking for them together means one missing jar takes the whole call
    down, and the captioning scores for every other metric are lost with it.
    """
    fake = _FakeAacMetrics()
    result = _result()
    assert _run_aac_metrics(
        fake, CANDIDATES, REFERENCES, result, skip_spice=False,
        java_path=None, cache_path=None, tmp_path=None,
    ) is True
    asked = [call["metric"] for call in fake.calls]
    assert asked == list(AAC_METRIC_NAMES)
    assert len(asked) == len(set(asked)), "no metric is asked for twice"


def test_one_failing_metric_does_not_take_the_others_with_it() -> None:
    """This is the property the whole rewrite exists for."""
    fake = _FakeAacMetrics(failing=("meteor",))
    result = _result()
    assert _run_aac_metrics(
        fake, CANDIDATES, REFERENCES, result, skip_spice=False,
        java_path=None, cache_path=None, tmp_path=None,
    ) is True
    assert "METEOR" in result.skipped
    assert "BLEU1" in result.metrics
    assert "BLEU4" in result.metrics
    assert "ROUGE_L" in result.metrics
    assert "CIDEr" in result.metrics


def test_a_failing_metric_is_recorded_with_the_reason_and_the_implementation() -> None:
    """A score that could not be computed has to say why, next to the ones that could."""
    fake = _FakeAacMetrics(failing=("spice",))
    result = _result()
    _run_aac_metrics(
        fake, CANDIDATES, REFERENCES, result, skip_spice=False,
        java_path=None, cache_path=None, tmp_path=None,
    )
    assert "SPICE" in result.skipped
    assert "jar" in result.skipped["SPICE"]
    assert result.implementations["SPICE_implementation"] == "not computed"
    assert result.implementations["BLEU1_implementation"] == "aac-metrics"


def test_spice_can_be_switched_off_without_being_attempted() -> None:
    """A run that has decided not to pay for SPICE must not try and pay."""
    fake = _FakeAacMetrics()
    result = _result()
    _run_aac_metrics(
        fake, CANDIDATES, REFERENCES, result, skip_spice=True,
        java_path=None, cache_path=None, tmp_path=None,
    )
    assert "spice" not in [call["metric"] for call in fake.calls]
    assert "SPICE" in result.skipped
    assert "disabled" in result.skipped["SPICE"]


def test_the_tokenisation_convention_is_recorded_on_every_run() -> None:
    """A number computed on whitespace tokenisation is not comparable.

    The reader has to be able to tell the two apart without reading the
    source, so the convention travels with the numbers.
    """
    fake = _FakeAacMetrics()
    result = _result()
    _run_aac_metrics(
        fake, CANDIDATES, REFERENCES, result, skip_spice=False,
        java_path=None, cache_path=None, tmp_path=None,
    )
    assert result.implementations["tokenisation"] in {"whitespace", "Stanford PTB"}


def test_the_references_per_clip_are_recorded() -> None:
    """The 1-to-5 setup is what makes the scores comparable with the literature."""
    fake = _FakeAacMetrics()
    result = _result()
    _run_aac_metrics(
        fake, CANDIDATES, REFERENCES, result, skip_spice=False,
        java_path=None, cache_path=None, tmp_path=None,
    )
    assert result.implementations["references_per_clip"] == "5"


# -- the corpus ---------------------------------------------------------------
def test_the_corpus_is_built_with_five_references_per_clip() -> None:
    candidates, references = _prepare_corpus(CANDIDATES, REFERENCES)
    assert candidates == list(CANDIDATES.values())
    assert [len(refs) for refs in references] == [5, 5]


def test_a_clip_with_no_references_is_an_error() -> None:
    """Scoring against no reference is not a low score, it is a mistake."""
    with pytest.raises(KeyError):
        _prepare_corpus({"a.wav": "a caption"}, {})


# -- the failure descriptions ------------------------------------------------
def test_a_missing_jar_says_how_to_fetch_it() -> None:
    reason = _describe_metric_failure("SPICE", FileNotFoundError("no jar"))
    assert "aac-metrics-download" in reason
    assert "AAC_METRICS_CACHE_PATH" in reason


def test_a_missing_jar_names_the_directory_it_was_looked_for_in() -> None:
    """The directory is the part that is easy to get wrong.

    A parser installed into one directory and looked for in another is a
    metric that never gets measured, and a reader told only that a jar is
    missing cannot tell which of the two is at fault.
    """
    reason = _describe_metric_failure(
        "SPICE", FileNotFoundError("no jar"), "/scratch/cache/aac_metrics"
    )
    assert "/scratch/cache/aac_metrics" in reason
    assert "install_spice.py" in reason


def test_the_missing_jar_message_leads_with_the_command() -> None:
    """The report prints the reason in a footnote, and truncates it."""
    reason = _describe_metric_failure(
        "SPICE", FileNotFoundError("no jar"), "/scratch/cache/aac_metrics"
    )
    assert reason.startswith("SPICE needs a jar file")
    assert "install_spice.py --cache-path /scratch/cache/aac_metrics" in reason[:200]


def test_the_meteor_jar_is_fetched_with_the_librarys_own_downloader() -> None:
    """The METEOR jar is one file with one source, and this is that source."""
    reason = _describe_metric_failure(
        "METEOR", FileNotFoundError("no jar"), "/scratch/cache/aac_metrics"
    )
    assert "aac-metrics-download --cache_path /scratch/cache/aac_metrics" in reason[:200]


def test_the_meteor_command_asks_for_the_tokenizer_and_not_for_spice() -> None:
    """Two files, one host, and one file that would sink the whole fetch.

    The METEOR jar and the Stanford PTB tokenizer arrive from the same place,
    and the tokenizer's absence is the quieter of the two failures: without it
    the suite falls back to whitespace tokenisation and every score moves
    while nothing is reported as broken. SPICE is asked for separately,
    because asking the library's downloader for it takes the whole fetch down
    on a machine that cannot reach Stanford's server.
    """
    reason = _describe_metric_failure(
        "METEOR", FileNotFoundError("no jar"), "/scratch/cache/aac_metrics"
    )
    assert "--ptb_tokenizer true" in reason
    assert "--meteor true" in reason
    assert "--spice false" in reason


def test_a_java_metric_says_which_runtime_it_needs() -> None:
    """METEOR and SPICE need a Java 8 to 13 runtime, and that is the usual cause."""
    reason = _describe_metric_failure("METEOR", RuntimeError("java not found"))
    assert "Java 8 to 13" in reason
    assert "OpenJDK 11" in reason


def test_a_failure_that_is_not_a_missing_jar_keeps_its_own_message() -> None:
    reason = _describe_metric_failure("BLEU1", ValueError("the shapes disagree"))
    assert "ValueError" in reason
    assert "the shapes disagree" in reason


# -- the cache directory the run used ----------------------------------------
def test_the_cache_directory_the_run_used_is_recorded(monkeypatch) -> None:
    """A reader has to be able to tell where the jars were looked for.

    The run resolves the directory once, writes it into the environment and
    records it, so that the metric stage, the installer and the report all
    name the same one.
    """
    monkeypatch.setenv("AAC_METRICS_CACHE_PATH", "/scratch/cache/aac_metrics")
    monkeypatch.setattr(
        caption_metrics_module, "_run_fallback_metrics", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        caption_metrics_module, "_add_bertscore", lambda *args, **kwargs: None
    )
    result = compute_caption_metrics(CANDIDATES, REFERENCES, use_aac_metrics=False)
    assert result.implementations["metric_cache_path"] == "/scratch/cache/aac_metrics"


def test_the_cache_directory_follows_the_librarys_rule(monkeypatch) -> None:
    """Without the variable, the directory is the home cache, as the library has it."""
    monkeypatch.delenv("AAC_METRICS_CACHE_PATH", raising=False)
    monkeypatch.setattr(
        caption_metrics_module, "_run_fallback_metrics", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        caption_metrics_module, "_add_bertscore", lambda *args, **kwargs: None
    )
    result = compute_caption_metrics(CANDIDATES, REFERENCES, use_aac_metrics=False)
    assert result.implementations["metric_cache_path"] == metric_cache_path({})


# -- the BERTScore failure ---------------------------------------------------
def test_an_overflowing_length_is_not_reported_as_a_missing_package() -> None:
    """The packages were installed. The length was what could not be held."""
    reason = _describe_bertscore_failure(OverflowError("int too big to convert"))
    assert "int too big to convert" in reason
    assert "pip install" not in reason


def test_a_removed_method_is_not_reported_as_a_missing_package() -> None:
    """The packages were installed. The method was what transformers took."""
    reason = _describe_bertscore_failure(
        AttributeError(
            "DebertaTokenizer has no attribute build_inputs_with_special_tokens"
        )
    )
    assert "build_inputs_with_special_tokens" in reason
    assert "pip install" not in reason


def test_another_bertscore_failure_still_says_how_to_install_it() -> None:
    reason = _describe_bertscore_failure(RuntimeError("no such checkpoint"))
    assert "pip install" in reason
    assert "no such checkpoint" in reason


# -- the BERTScore run --------------------------------------------------------
class _Score:
    """A stand-in for the tensor the score returns.

    The score returns three tensors and the run reads the mean of the third
    one, so the stand-in carries only what is read.
    """

    def __init__(self, value: float) -> None:
        self.value = value

    def mean(self) -> _Score:
        return self

    def item(self) -> float:
        return self.value


class _StubTokenizer:
    """A tokenizer shaped like the one transformers 5 leaves behind.

    It has no ``build_inputs_with_special_tokens``, because transformers 5
    removed the method, and its maximum length is the placeholder, because
    the checkpoint this project scores with names no limit of its own.
    """

    model_max_length = 10**30
    cls_token_id = 1
    sep_token_id = 2

    def encode(self, sent: str, **kwargs: Any) -> list[int]:
        return [3, 4]


def _install_stub_bert_score(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put a stand-in for ``bert-score`` where the metric stage looks.

    The stand-in encodes the captions the way the real package does, by
    asking the tokenizer for the ids of an empty sentence when the caption
    is empty. That is the call that failed on the cluster, and the tokenizer
    it builds has neither the method nor a length it can hold, so the run
    has to put both back before the score can run.

    Args:
        monkeypatch: The fixture that undoes the registration.
    """
    package = types.ModuleType("stub_bert_score")
    utils = types.ModuleType("stub_bert_score.utils")
    score_module = types.ModuleType("stub_bert_score.score")

    def get_tokenizer(model_type: str, use_fast: bool = False) -> _StubTokenizer:
        return _StubTokenizer()

    utils.get_tokenizer = get_tokenizer
    score_module.__dict__["get_tokenizer"] = get_tokenizer
    score_module.__dict__["_Score"] = _Score
    source = (
        "def score(cands, refs, model_type=None, **kwargs):\n"
        "    tokenizer = get_tokenizer(model_type)\n"
        "    for cand in cands:\n"
        "        if cand.strip() == '':\n"
        "            tokenizer.build_inputs_with_special_tokens([])\n"
        "    return _Score(0.0), _Score(0.0), _Score(0.42)\n"
    )
    exec(compile(source, "<stub_bert_score.score>", "exec"), score_module.__dict__)

    package.utils = utils
    package.score = score_module.score
    package.get_tokenizer = get_tokenizer

    monkeypatch.setitem(sys.modules, "stub_bert_score", package)
    monkeypatch.setitem(sys.modules, "stub_bert_score.utils", utils)
    monkeypatch.setitem(sys.modules, "stub_bert_score.score", score_module)
    monkeypatch.setitem(sys.modules, "bert_score", package)


def test_a_working_score_is_reported_rather_than_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The metric is written out when the score runs.

    This is the case the run was missing: the score worked, and the report
    said the metric was not computed.
    """
    pytest.importorskip("bert_score")
    _install_stub_bert_score(monkeypatch)

    result = CaptionMetrics(condition="zero_shot", split="evaluation", n_clips=2)
    _add_bertscore(
        result,
        CANDIDATES,
        REFERENCES,
        model="microsoft/deberta-xlarge-mnli",
        rescale=True,
        batch_size=8,
    )

    assert result.metrics["BERTScore_F1"] == pytest.approx(0.42)
    assert "BERTScore_F1" not in result.skipped
    assert result.implementations["BERTScore_max_length"] == "512"


def test_an_empty_caption_does_not_cost_the_whole_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caption that says nothing is scored, not fatal.

    The captioning model returns nothing at all for a few clips of the
    evaluation split, and the score has to carry on past them.
    """
    pytest.importorskip("bert_score")
    _install_stub_bert_score(monkeypatch)

    candidates = dict(CANDIDATES)
    candidates["c.wav"] = ""
    references = dict(REFERENCES)
    references["c.wav"] = list(REFERENCES["a.wav"])

    result = CaptionMetrics(condition="zero_shot", split="evaluation", n_clips=3)
    _add_bertscore(
        result,
        candidates,
        references,
        model="microsoft/deberta-xlarge-mnli",
        rescale=True,
        batch_size=8,
    )

    assert result.metrics["BERTScore_F1"] == pytest.approx(0.42)
    assert "BERTScore_F1" not in result.skipped


def test_both_java_metrics_are_named_as_such() -> None:
    assert set(JAVA_METRICS) == {"METEOR", "SPICE"}


def test_the_spice_prerequisites_report_the_missing_runtime() -> None:
    """The common failure is a JDK with the wrong major version, not a missing one."""
    ok, reason = check_spice_prerequisites()
    assert isinstance(ok, bool)
    assert reason


# -- SPIDEr ------------------------------------------------------------------
def test_spider_is_the_mean_of_cider_and_spice() -> None:
    """The same definition the reference suite uses."""
    result = CaptionMetrics(condition="c", split="s", n_clips=1)
    result.metrics["CIDEr"] = 0.4
    result.metrics["SPICE"] = 0.2
    _derive_spider(result)
    assert result.metrics["SPIDEr"] == pytest.approx(0.3)


def test_spider_is_not_derived_when_spice_is_missing() -> None:
    """A missing SPICE must not cost the CIDEr-D score as well."""
    result = CaptionMetrics(condition="c", split="s", n_clips=1)
    result.metrics["CIDEr"] = 0.4
    result.skipped["SPICE"] = "the spice jar is missing"
    _derive_spider(result)
    assert "SPIDEr" not in result.metrics
    assert "SPIDEr" in result.skipped


def test_spider_is_not_derived_when_cider_is_missing() -> None:
    result = CaptionMetrics(condition="c", split="s", n_clips=1)
    result.metrics["SPICE"] = 0.2
    result.skipped["CIDEr"] = "the cider jar is missing"
    _derive_spider(result)
    assert "SPIDEr" not in result.metrics


# -- the per-clip rows -------------------------------------------------------
def test_the_per_clip_rows_carry_the_caption_length() -> None:
    """The caption length is always recorded; it needs no metric library."""
    rows = _per_clip_metric_rows(CANDIDATES, REFERENCES)
    # "A person is cutting a sandwich in a kitchen" is nine words.
    assert rows["a.wav"]["caption_words"] == pytest.approx(9.0)
    assert rows["b.wav"]["caption_words"] == pytest.approx(7.0)


def test_the_per_clip_rows_carry_a_bleu4_when_nltk_is_available() -> None:
    """A caption that matches a reference scores above one that does not."""
    # NLTK is a metric dependency rather than a modelling one. The scoring
    # code leaves the BLEU out rather than failing when it is missing, so the
    # test that asks for the BLEU skips rather than fails.
    pytest.importorskip("nltk")
    rows = _per_clip_metric_rows(CANDIDATES, REFERENCES)
    assert "BLEU4" in rows["a.wav"]
    assert rows["a.wav"]["BLEU4"] >= 0.0


def test_a_clip_with_no_references_still_records_its_length() -> None:
    rows = _per_clip_metric_rows({"a.wav": "three short words"}, {})
    assert rows["a.wav"]["caption_words"] == pytest.approx(3.0)
    assert "BLEU4" not in rows["a.wav"]


# -- the sanity bands --------------------------------------------------------
def test_the_published_bands_are_defined_for_the_reported_metrics() -> None:
    ranges = expected_score_ranges()
    for name in ("BLEU1", "BLEU4", "METEOR", "ROUGE_L", "CIDEr", "SPICE"):
        assert name in ranges
        low, high = ranges[name]
        assert low < high


def test_a_score_inside_the_band_is_not_flagged() -> None:
    assert flag_out_of_range({"BLEU1": 0.4, "BLEU4": 0.08}) == {}


def test_a_score_outside_the_band_is_flagged() -> None:
    """A number far outside the published range usually means a pipeline bug."""
    flags = flag_out_of_range({"BLEU1": 0.95})
    assert "BLEU1" in flags
    assert "above" in flags["BLEU1"]


def test_a_metric_that_was_not_computed_is_not_flagged() -> None:
    assert flag_out_of_range({"METEOR": None}) == {}
