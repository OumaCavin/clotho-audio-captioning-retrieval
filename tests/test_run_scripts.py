"""Tests for the run scripts' pure logic and the figure renderers.

The scripts are thin wrappers around the library, so what is worth testing is
the logic that does not exist anywhere else: turning per-query ranks into one
score vector per metric, the table formatting, and the figure renderers. The
renderers in particular can only fail at draw time, so they are exercised here
against synthetic payloads rather than being trusted until someone runs them.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load_script(name: str):
    """Import a script by path, since scripts/ is not a package."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def eval_script():
    return _load_script("run_retrieval_eval")


@pytest.fixture(scope="module")
def figures_script():
    return _load_script("make_figures")


@pytest.fixture(scope="module")
def finetune_script():
    return _load_script("run_finetune")


@pytest.fixture(scope="module")
def audit_script():
    return _load_script("audit_audio_range")


# -- the fine-tune entry point ----------------------------------------------
#
# The fine-tune is the longest stage of the job and the last one that runs
# before the captioning that depends on it, so a call that does not match the
# trainer's signature is not a crash in the first second. It is a crash after
# the model has been loaded onto the GPU, and it happens hours into a
# two-day allocation, with everything before it already spent.


def _fake_split(name: str, count: int = 5):
    """A split of the right shape, without any data on disk."""
    from clotho_retrieval.data.clotho import ClothoItem, ClothoSplit

    items = [
        ClothoItem(
            file_name=f"{name}-{index}.wav",
            split=name,
            captions=("A caption for the clip", "Another caption for it"),
        )
        for index in range(count)
    ]
    return ClothoSplit(name=name, items=items)


def _patch_the_finetune_script(finetune_script, monkeypatch, recorded, tmp_path):
    """Replace everything the entry point calls with something cheap.

    The trainer is the part that cannot run here, so it is replaced by a
    recorder. The recorder still binds its call against the real signature,
    which is the point of the test.
    """
    from clotho_retrieval.finetune.train_lora import TrainingOutcome, run_lora_finetune

    monkeypatch.setattr(
        finetune_script, "check_dependency_versions", lambda *a, **k: None
    )

    def fake_load_split(root, split, require_audio=False):
        return _fake_split(split)

    monkeypatch.setattr(finetune_script, "load_split", fake_load_split)

    def fake_trainer(*args, **kwargs):
        # Binding against the real signature turns a mismatched call into a
        # failure here, where the message can be read, rather than into a
        # TypeError on a GPU node hours later.
        inspect.signature(run_lora_finetune).bind(*args, **kwargs)
        recorded["args"] = args
        recorded["kwargs"] = kwargs
        # The real outcome object, not a stand-in for it. A stand-in carries
        # whatever attribute names the test author thought of, and a name the
        # script asks for that the outcome does not have is exactly the kind
        # of mistake a stand-in hides: the test passed while the script died
        # with an AttributeError after the training had finished.
        return TrainingOutcome(
            run_name="test-run",
            output_dir=str(tmp_path / "adapter"),
            adapter_path=str(tmp_path / "adapter"),
            train_loss=1.25,
            train_runtime_s=60.0,
            peak_gpu_gb=10.0,
            n_train_records=32,
        )

    monkeypatch.setattr(finetune_script, "run_lora_finetune", fake_trainer)
    return recorded


def test_the_finetune_entry_point_calls_the_trainer_with_the_arguments_it_takes(
    finetune_script, monkeypatch, tmp_path
):
    """The trainer's signature is not the script's to guess.

    The script used to call the trainer with the whole configuration object
    and a ``limit`` keyword. The trainer takes four configuration objects,
    two of them required, and has no ``limit`` parameter at all, so the call
    raised a TypeError. Nothing about that is visible without a GPU, and the
    stage it breaks is the one that follows the two-hour captioning stage.
    """
    recorded: dict = {}
    _patch_the_finetune_script(finetune_script, monkeypatch, recorded, tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_finetune.py", "--config", str(ROOT / "configs" / "finetune.yaml")],
    )

    status = finetune_script.main()

    assert status == 0
    assert len(recorded["args"]) == 4, (
        "the trainer takes the four configuration objects, one per argument"
    )
    config = finetune_script.load_config(ROOT / "configs" / "finetune.yaml")
    assert recorded["args"] == (config.train, config.model, config.data, config.caption)
    assert "train_split" in recorded["kwargs"]
    assert "eval_split" in recorded["kwargs"]


def test_the_finetune_entry_point_limits_the_split_it_trains_on(
    finetune_script, monkeypatch, tmp_path
):
    """A smoke test has to train on fewer clips, and the index has to follow.

    The split is indexed by clip name, and the index is derived from the
    items. A truncated split that kept the full index would still answer for
    clips that are not in it, and the trainer would collate a clip that the
    caller believes is not there.
    """
    recorded: dict = {}
    _patch_the_finetune_script(finetune_script, monkeypatch, recorded, tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_finetune.py",
            "--config",
            str(ROOT / "configs" / "finetune.yaml"),
            "--limit",
            "2",
        ],
    )

    status = finetune_script.main()

    assert status == 0
    train_split = recorded["kwargs"]["train_split"]
    assert len(train_split) == 2
    assert train_split.file_names == ["development-0.wav", "development-1.wav"]
    # The third clip is not in the split, and the index has to say so.
    assert train_split.get("development-2.wav") is None
    with pytest.raises(KeyError):
        train_split["development-2.wav"]


def test_the_finetune_entry_point_can_skip_the_evaluation(
    finetune_script, monkeypatch, tmp_path
):
    """The evaluation split is optional, and saying so has to be enough.

    The validation audio is a precondition for the training split only when
    the evaluation runs. A rehearsal on a machine that has the development
    audio but not the validation audio has to be able to say so.
    """
    recorded: dict = {}
    _patch_the_finetune_script(finetune_script, monkeypatch, recorded, tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_finetune.py",
            "--config",
            str(ROOT / "configs" / "finetune.yaml"),
            "--no-eval",
        ],
    )

    status = finetune_script.main()

    assert status == 0
    assert recorded["kwargs"]["eval_split"] is None


# -- per-query scores -------------------------------------------------------


def test_per_query_scores_agree_with_the_metrics_module(eval_script):
    """The bootstrapped vector must be the same statistic as the headline.

    If these diverge the confidence interval describes a different quantity
    from the point estimate, which is the one mistake a results table can hide
    completely.
    """
    from clotho_retrieval.metrics.retrieval_metrics import compute_retrieval_metrics

    ranks = np.array([1, 2, 5, 10, 11, 400])
    scores = eval_script.per_query_scores(ranks, recall_at=(1, 5, 10), map_at=(10,))

    assert set(scores) == {"R@1", "R@5", "R@10", "mAP@10", "MRR"}
    assert scores["R@1"].tolist() == [1, 0, 0, 0, 0, 0]
    assert scores["R@5"].tolist() == [1, 1, 1, 0, 0, 0]
    assert scores["R@10"].tolist() == [1, 1, 1, 1, 0, 0]
    # AP@10 is 1/rank inside the cut-off and 0 outside it.
    assert scores["mAP@10"].tolist() == [1.0, 0.5, 0.2, 0.1, 0.0, 0.0]
    assert scores["MRR"].tolist() == [1.0, 0.5, 0.2, 0.1, 1 / 11, 1 / 400]

    metrics = compute_retrieval_metrics(
        ranks, clip_ids=[f"c{i}" for i in range(6)],
        query_clip_ids=[f"c{i}" for i in range(6)],
        recall_at=(1, 5, 10), map_at=(10,), report_file_level=False,
    )
    assert float(scores["R@1"].mean()) == metrics.recall_at_k[1]
    assert float(scores["mAP@10"].mean()) == metrics.map_at_k[10]


def test_per_query_scores_respects_the_requested_k_values(eval_script):
    scores = eval_script.per_query_scores(
        np.array([3]), recall_at=(1, 3), map_at=(5,)
    )
    assert "R@3" in scores and "mAP@5" in scores
    assert "R@10" not in scores


# -- intervals --------------------------------------------------------------


def test_bootstrap_all_is_keyed_by_metric_then_condition(eval_script):
    scores = {"R@1": np.array([1.0, 0.0, 1.0, 1.0])}
    groups = ["a", "a", "b", "b"]

    out = eval_script.bootstrap_all(
        scores, groups, n_resamples=200, confidence_level=0.95,
        seed=3407, label="zero_shot",
    )

    assert set(out) == {"R@1"}
    entry = out["R@1"]["zero_shot"]
    assert entry["estimate"] == pytest.approx(0.75)
    assert entry["ci_low"] <= entry["estimate"] <= entry["ci_high"]
    # The interval must be reported over clips, not over queries.
    assert entry["n_units"] == 2
    assert entry["unit"] == "clip"


def test_compare_pair_reports_a_paired_delta_with_an_effect_size(eval_script):
    # Six clips of two queries each, with fine-tuned strictly better on every
    # clip. A fixture in which some clips do not move would let the cluster
    # bootstrap draw an all-zero replicate, and the lower bound would sit on
    # zero for want of clusters rather than for want of effect.
    groups = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f"]
    a = {"R@1": np.ones(12)}
    b = {"R@1": np.array([1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0], dtype=float)}

    out = eval_script.compare_pair(
        a, b, groups, label_a="fine_tuned", label_b="zero_shot",
        n_resamples=200, confidence_level=0.95, seed=3407,
    )

    entry = out["R@1"]
    assert entry["per_condition"]["fine_tuned"]["estimate"] == pytest.approx(1.0)
    assert entry["per_condition"]["zero_shot"]["estimate"] == pytest.approx(1 / 3)
    delta = entry["per_condition"]["delta_fine_tuned_minus_zero_shot"]
    assert delta["estimate"] == pytest.approx(2 / 3)
    # Every clip improved, so no resample can pull the mean below 0.5.
    assert delta["ci_low"] >= 0.5
    assert "excludes zero" in entry["verdict"]
    assert entry["cohen_dz"] > 0.0


def test_compare_pair_reports_no_difference_when_conditions_are_identical(eval_script):
    groups = ["a", "a", "b", "b"]
    scores = {"R@1": np.array([1.0, 0.0, 1.0, 1.0])}

    entry = eval_script.compare_pair(
        scores, scores, groups, label_a="fine_tuned", label_b="zero_shot",
        n_resamples=200, confidence_level=0.95, seed=3407,
    )["R@1"]

    delta = entry["per_condition"]["delta_fine_tuned_minus_zero_shot"]
    assert delta["estimate"] == pytest.approx(0.0)
    assert "not distinguishable from zero" in entry["verdict"]
    assert entry["cohen_dz"] == pytest.approx(0.0)


def test_format_ci_renders_estimate_and_both_limits(eval_script):
    text = eval_script.format_ci({"estimate": 0.1234, "ci_low": 0.1, "ci_high": 0.2})
    assert text == "0.1234 [0.1000, 0.2000]"


# -- figures ----------------------------------------------------------------
#
# The renderers themselves are covered in tests/test_figures.py. What is
# tested here is the driver: that it finds the artefacts the pipeline writes,
# that every figure it draws comes with the numbers it was drawn from, and
# that the manifest says which figures exist, which were considered and not
# produced, and which inputs were looked for and not found.

CLIPS = [f"clip_{index:03d}" for index in range(12)]
SYSTEMS = ["gemma4_e2b_zero_shot_dense", "gemma4_e2b_fine_tuned_dense"]


def _interval() -> dict:
    return {
        "estimate": 0.25,
        "ci_low": 0.15,
        "ci_high": 0.35,
        "confidence_level": 0.95,
        "n_resamples": 200,
        "n_units": 12,
        "unit": "clip",
        "replicate_histogram": {
            "edges": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "counts": [5, 30, 100, 55, 10],
        },
    }


def _system_row(system: str, r1: float) -> dict:
    return {
        "system": system,
        "R@1": r1,
        "R@5": r1 * 2,
        "R@10": r1 * 3,
        "mAP@10": r1,
        "median_rank": 12,
        "mean_rank": 40.5,
        "n_queries": 60,
        "gallery_size": 12,
    }


def _write_json(path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_artefacts(results, training) -> None:
    """Write one of every artefact the pipeline writes, in its own shape."""
    results.mkdir(parents=True, exist_ok=True)
    training.mkdir(parents=True, exist_ok=True)

    _write_json(
        results / "retrieval_summary.json",
        {
            "conditions": {
                "zero_shot": {
                    "systems": [_system_row(SYSTEMS[0], 0.05)],
                    "intervals": {"R@1": {"zero_shot": _interval()}},
                },
                "fine_tuned": {
                    "systems": [_system_row(SYSTEMS[1], 0.20)],
                    "intervals": {"R@1": {"fine_tuned": _interval()}},
                },
            },
            "comparison": {
                "system": "gemma4_e2b_dense",
                "design": "paired percentile bootstrap over clips",
                "metrics": {
                    metric: {
                        "per_condition": {
                            "zero_shot": _interval(),
                            "fine_tuned": _interval(),
                            "delta_fine_tuned_minus_zero_shot": _interval(),
                        },
                        "cohen_dz": 0.9,
                        "verdict": "fine_tuned is better",
                    }
                    for metric in ("R@1", "R@5", "R@10", "mAP@10")
                },
            },
        },
    )
    for condition in ("zero_shot", "fine_tuned"):
        _write_json(
            results / f"captions_{condition}_evaluation.json",
            {
                "condition": condition,
                "captions": [
                    {"file_name": clip, "caption": f"A person is doing something with {index}"}
                    for index, clip in enumerate(CLIPS)
                ],
            },
        )
        _write_json(
            results / f"caption_metrics_{condition}_evaluation.json",
            {
                "condition": condition,
                "metrics": {"BLEU1": 0.31, "BLEU4": 0.08, "ROUGE_L": 0.22, "CIDEr": 0.44},
                "skipped": {"SPICE": "the spice jar is missing"},
                "implementations": {"tokenisation": "whitespace"},
                "per_clip": {
                    clip: {"caption_words": 7.0 + index, "BLEU4": 0.05 + index * 0.01}
                    for index, clip in enumerate(CLIPS)
                },
            },
        )
    _write_json(
        results / f"failures_{SYSTEMS[1]}.json",
        {
            "system": SYSTEMS[1],
            "n_queries": 60,
            "n_failures": 45,
            "category_counts": {
                "caption_omits_detail": 30,
                "ambiguous_gallery": 10,
                "lexical_mismatch": 5,
            },
            "category_shares": {
                "caption_omits_detail": 0.67,
                "ambiguous_gallery": 0.22,
                "lexical_mismatch": 0.11,
            },
            "mean_rank_by_category": {
                "caption_omits_detail": 257.6,
                "ambiguous_gallery": 58.5,
                "lexical_mismatch": 43.5,
            },
            "mean_margin_failures": 0.29,
            "mean_margin_successes": 0.07,
        },
    )
    _write_json(
        results / "retrieval_zero_shot_evaluation.json",
        {
            "systems": [],
            "rows": [],
            "ranks": {system: [index % 12 + 1 for index in range(60)] for system in SYSTEMS},
            "query_clip_ids": {
                system: [CLIPS[index % 12] for index in range(60)] for system in SYSTEMS
            },
        },
    )
    _write_json(
        results / "compute_cost.json",
        {
            "stages": [
                {"stage": "caption_zero_shot", "wall_clock_s": 820.0, "peak_gpu_gb": 12.5},
                {"stage": "finetune", "wall_clock_s": 420.0, "peak_gpu_gb": 28.0},
            ],
            "total": {"wall_clock_s": 1240.0},
        },
    )
    _write_json(
        training / "training_history.json",
        {
            "run_name": "gemma4-e2b-clotho-lora",
            "n_records": 10,
            "records": [
                {"loss": 6.7 - index * 0.4, "learning_rate": 2e-4, "epoch": index / 4, "step": index * 10}
                for index in range(10)
            ],
            "final": {"train_loss": 1.7, "eval_loss": 1.8},
        },
    )


def test_the_driver_finds_every_artefact_it_can_build_a_figure_from(
    figures_script, tmp_path
):
    results = tmp_path / "results"
    training = tmp_path / "runs"
    _write_artefacts(results, training)

    artefacts = figures_script.collect_artefacts([results], [training])
    assert artefacts.summary is not None
    assert set(artefacts.caption_payloads) == {"zero_shot", "fine_tuned"}
    assert set(artefacts.caption_metrics) == {"zero_shot", "fine_tuned"}
    assert artefacts.failure_reports
    assert artefacts.retrieval_runs
    assert artefacts.cost_reports
    assert artefacts.training_history is not None


def test_the_driver_reports_nothing_when_the_directory_is_empty(figures_script, tmp_path):
    artefacts = figures_script.collect_artefacts([tmp_path], [])
    assert artefacts.summary is None
    assert artefacts.caption_payloads == {}
    assert artefacts.caption_metrics == {}
    assert artefacts.failure_reports == {}
    assert artefacts.training_history is None


def test_the_driver_writes_a_dataset_for_every_figure(figures_script, tmp_path):
    """A figure that cannot be checked against its own numbers is a claim.

    Every picture the driver draws has to come with the JSON it was drawn
    from, so a reader never has to re-run the pipeline to find out what a
    panel means.
    """
    pytest.importorskip("matplotlib")
    results = tmp_path / "results"
    training = tmp_path / "runs"
    _write_artefacts(results, training)
    out = tmp_path / "figures"

    artefacts = figures_script.collect_artefacts([results], [training])
    written = figures_script.build_figures(artefacts, out)

    assert written, "the artefacts support a set of figures"
    for name in written:
        figure = out / name
        assert figure.exists() and figure.stat().st_size > 1000, name
        dataset = out / "data" / f"{Path(name).stem}.json"
        assert dataset.exists(), f"{name} has no dataset"
        payload = json.loads(dataset.read_text(encoding="utf-8"))
        assert payload, f"the dataset for {name} is empty"


def test_the_manifest_names_the_figures_and_their_datasets(figures_script, tmp_path):
    pytest.importorskip("matplotlib")
    results = tmp_path / "results"
    training = tmp_path / "runs"
    _write_artefacts(results, training)
    out = tmp_path / "figures"

    artefacts = figures_script.collect_artefacts([results], [training])
    written = figures_script.build_figures(artefacts, out)
    manifest = figures_script.build_manifest(artefacts, written)

    assert {entry["figure"] for entry in manifest["figures"]} == set(written)
    for entry in manifest["figures"]:
        assert (out / entry["dataset"]).exists()
    assert manifest["artefacts_read"]
    assert manifest["conditions"]["captions"] == ["fine_tuned", "zero_shot"]


def test_the_manifest_records_the_figures_that_were_considered_and_not_produced(
    figures_script, tmp_path,
):
    """An omission that is on the record is a decision; one that is not is a gap."""
    pytest.importorskip("matplotlib")
    results = tmp_path / "results"
    training = tmp_path / "runs"
    _write_artefacts(results, training)
    out = tmp_path / "figures"

    artefacts = figures_script.collect_artefacts([results], [training])
    written = figures_script.build_figures(artefacts, out)
    manifest = figures_script.build_manifest(artefacts, written)

    assert manifest["rejected_figures"]
    for name, reason in manifest["rejected_figures"].items():
        assert reason, name
    produced = {entry["figure"] for entry in manifest["figures"]}
    assert not produced & set(manifest["rejected_figures"])


def test_the_manifest_records_the_artefacts_it_looked_for_and_did_not_find(
    figures_script, tmp_path,
):
    """The manifest is the record of what the figures were built from.

    The artefacts that were looked for and not found belong in it as much
    as the ones that were read.
    """
    results = tmp_path / "results"
    training = tmp_path / "runs"
    _write_artefacts(results, training)
    # A directory that was searched but holds nothing.
    empty = tmp_path / "empty"
    empty.mkdir()

    artefacts = figures_script.collect_artefacts([results, empty], [training])
    manifest = figures_script.build_manifest(artefacts, [])
    # The retrieval summary is one artefact and it was found, so nothing is
    # missing. A per-condition directory that holds no summary is not a
    # missing summary: the project never puts one there.
    assert manifest["artefacts_missing"] == []
    # Everything that was found is named as a source.
    assert str(results / "retrieval_summary.json") in manifest["artefacts_read"]


def test_a_summary_that_is_nowhere_is_recorded_once_and_not_once_per_directory(
    figures_script, tmp_path,
):
    """The retrieval summary lives at the root of the results tree.

    A manifest that lists it as missing in every directory sends the reader
    looking for something the project never puts there, and a manifest that
    lists it once tells the reader exactly where it was looked for.
    """
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    artefacts = figures_script.collect_artefacts([first, second], [])

    assert artefacts.missing == [str(first / "retrieval_summary.json")]


def test_the_training_history_is_looked_for_in_one_place(
    figures_script, tmp_path,
):
    """The training history is one artefact as well.

    It is written by the fine-tune stage into the run directory, so a second
    run directory that holds none of it is not a missing training history.
    """
    results = tmp_path / "results"
    training = tmp_path / "runs"
    _write_artefacts(results, training)
    other = tmp_path / "other_runs"
    other.mkdir()

    artefacts = figures_script.collect_artefacts([results], [training, other])

    assert artefacts.training_history is not None
    assert not [
        path for path in artefacts.missing if path.endswith("training_history.json")
    ]


def test_each_condition_is_paired_with_its_own_ranks(figures_script, tmp_path):
    """A condition's captions are read against that condition's ranks.

    Reading the fine-tuned captions against the zero-shot ranks would answer
    a question nobody asked, and would answer it wrongly.
    """
    results = tmp_path / "results"
    training = tmp_path / "runs"
    _write_artefacts(results, training)

    artefacts = figures_script.collect_artefacts([results], [training])
    by_condition = figures_script.ranks_by_condition(artefacts)

    assert set(by_condition) == {"zero_shot", "fine_tuned"}
    assert by_condition["zero_shot"] is not by_condition["fine_tuned"]


def test_the_condition_of_a_system_is_the_middle_of_its_name(figures_script):
    """The systems are named after the model, the condition and the retriever."""
    assert figures_script.condition_of_system("gemma4_e2b_zero_shot_dense") == (
        "zero_shot"
    )
    assert figures_script.condition_of_system("gemma4_e2b_fine_tuned_dense") == (
        "fine_tuned"
    )
    # A name that does not follow the convention keeps its own name rather
    # than being cut in half.
    assert figures_script.condition_of_system("gemma4_e2b_oracle") == "oracle"


def test_the_condition_is_read_from_the_artefact_file_name(figures_script):
    """The artefacts are named ``<prefix>_<condition>_<split>.json``."""
    assert figures_script._condition_of("captions_zero_shot_evaluation", "captions_") == (
        "zero_shot"
    )
    assert figures_script._condition_of(
        "caption_metrics_fine_tuned_evaluation", "caption_metrics_"
    ) == "fine_tuned"
    # A name with no split keeps all of itself: the split is recognised by
    # name, so a condition that contains an underscore is not cut in half.
    assert figures_script._condition_of("failures_gemma4_e2b_dense", "failures_") == (
        "gemma4_e2b_dense"
    )
    assert figures_script._condition_of("retrieval_zero_shot", "retrieval_") == (
        "zero_shot"
    )


def test_the_driver_exits_non_zero_when_there_is_nothing_to_draw(
    figures_script, tmp_path, monkeypatch
):
    """A stage that drew nothing has to say so through its exit status.

    A job that finished with a failed stage used to exit 0, so the queue
    said the run was fine while half of the report was missing.
    """
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_figures.py",
            "--results",
            str(tmp_path),
            "--training",
            str(tmp_path / "no-such-directory"),
            "--out",
            str(tmp_path / "figures"),
        ],
    )
    assert figures_script.main() == 1
    # The manifest is still written, so the reason is on the record.
    manifest = json.loads((tmp_path / "figures" / "eda_report.json").read_text())
    assert manifest["figures"] == []


def test_the_driver_exits_zero_when_it_drew_something(
    figures_script, tmp_path, monkeypatch
):
    pytest.importorskip("matplotlib")
    results = tmp_path / "results"
    training = tmp_path / "runs"
    _write_artefacts(results, training)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_figures.py",
            "--results",
            str(results),
            "--training",
            str(training),
            "--out",
            str(tmp_path / "figures"),
        ],
    )
    assert figures_script.main() == 0
    manifest = json.loads((tmp_path / "figures" / "eda_report.json").read_text())
    assert manifest["figures"]


# -- the audio range audit --------------------------------------------------


def _write_wav(path, samples, sample_rate, subtype):
    """Write a WAV file for the audit to measure."""
    import soundfile as sf

    sf.write(str(path), samples, sample_rate, subtype=subtype)


def _full_scale_white(seconds: float = 1.0, seed: int = 20261023):
    """A signal whose samples sit at plus or minus one."""
    rng = np.random.default_rng(seed)
    n = int(seconds * 44100)
    return rng.choice([-1.0, 1.0], size=n).astype(np.float32)


def test_the_audit_separates_the_decoded_peak_from_the_resampled_peak(
    audit_script, tmp_path
):
    """The two peaks are different quantities and must not be merged.

    A resampler reconstructs a bandlimited signal and the reconstruction
    rings, so the resampled peak of a file whose samples never leave
    [-1, 1] can be well past it. The audit exists to keep the two apart:
    the decoded peak is the file's own content and the resampled peak is
    the converter's, and a threshold applied to the second one cannot tell
    a resampling artefact from a decoding bug.
    """
    _write_wav(
        tmp_path / "loud.wav",
        _full_scale_white(),
        44100,
        subtype="PCM_16",
    )

    summary = audit_script.audit_directory(tmp_path)

    assert summary["n_files"] == 1
    record = summary["files"][0]
    assert record["decoded_peak"] <= 1.0, "a PCM_16 file cannot decode past full scale"
    assert record["resampled_peak"] > record["decoded_peak"], (
        "the reconstruction rings, so the resampled peak is the larger one"
    )
    # The decoded distribution and the resampled distribution are reported
    # separately, so a reader cannot mistake one for the other.
    assert summary["decoded_peak"]["max"] <= 1.0
    assert summary["resampled_peak"]["max"] > 1.0
    assert summary["n_decoded_above"]["1.25"] == 0
    assert summary["n_resampled_above"]["1.25"] == 1


def test_the_audit_flags_the_files_the_pipeline_would_raise_on(audit_script, tmp_path):
    """A file that cannot have decoded correctly is named, not averaged away.

    A float file whose samples were never divided by 32768 decodes to 32767,
    which is a broken decode and is raised on by the pipeline. A 16-bit file
    at full scale is a perfectly good recording and is not. The audit has to
    tell those two apart the same way the pipeline does.
    """
    _write_wav(
        tmp_path / "good.wav",
        _full_scale_white(seconds=0.5),
        44100,
        subtype="PCM_16",
    )
    _write_wav(
        tmp_path / "broken.wav",
        np.full(44100, 32767.0, dtype=np.float32),
        44100,
        subtype="FLOAT",
    )

    summary = audit_script.audit_directory(tmp_path)

    by_name = {record["file"]: record for record in summary["files"]}
    assert by_name["good.wav"]["would_raise"] is False
    assert by_name["broken.wav"]["would_raise"] is True
    assert summary["n_would_raise"] == 1
    assert summary["subtypes"] == {"PCM_16": 1, "FLOAT": 1}


def test_the_audit_can_skip_the_resampling(audit_script, tmp_path):
    """The decoded peaks alone are worth having when the conversion is slow.

    The resampling is the expensive half of the measurement, and the
    decoded peaks are the ones the pipeline's ceiling is checked against.
    """
    _write_wav(
        tmp_path / "loud.wav",
        _full_scale_white(seconds=0.5),
        44100,
        subtype="PCM_16",
    )

    summary = audit_script.audit_directory(tmp_path, measure_resampled=False)

    record = summary["files"][0]
    assert record["decoded_peak"] > 0.9
    assert record["resampled_peak"] == record["decoded_peak"]


def test_the_audit_says_so_when_there_is_no_audio(audit_script, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        audit_script.audit_directory(empty)
