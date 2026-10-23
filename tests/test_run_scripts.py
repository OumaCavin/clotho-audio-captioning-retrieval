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


def _summary_payload() -> dict:
    """A retrieval summary shaped exactly like the one the script writes."""
    return {
        "systems": [
            {"system": "gemma4_e2b_zero_shot_dense", "R@1": 0.08, "R@5": 0.20, "R@10": 0.30},
            {"system": "oracle_human_captions", "R@1": 0.30, "R@5": 0.55, "R@10": 0.70},
        ],
        "comparison": {
            "system": "dense",
            "design": "paired percentile bootstrap over clips",
            "metrics": {
                metric: {
                    "per_condition": {
                        "fine_tuned": {"estimate": 0.10, "ci_low": 0.05, "ci_high": 0.15},
                        "zero_shot": {"estimate": 0.08, "ci_low": 0.03, "ci_high": 0.13},
                        "delta_fine_tuned_minus_zero_shot": {
                            "estimate": 0.02, "ci_low": -0.01, "ci_high": 0.05,
                        },
                    },
                    "cohen_dz": 0.2,
                    "verdict": "not distinguishable from zero (interval contains zero)",
                }
                for metric in ("R@1", "R@5", "R@10", "mAP@10")
            },
        },
    }


def test_every_figure_renders_a_non_empty_file(figures_script, tmp_path):
    pytest.importorskip("matplotlib")

    summary = _summary_payload()
    failures = {
        "category_counts": {"caption_too_generic": 120, "gallery_confusion": 80,
                            "caption_omits_detail": 20},
        "category_shares": {},
    }
    captions = {
        "zero_shot": {"captions": [{"caption": "Birds chirping in a quiet garden"},
                                   {"caption": "Some background noise is heard"}]},
        "fine_tuned": {"captions": [{"caption": "A lawnmower cuts grass near a hedge"}]},
    }

    cases = [
        (figures_script.figure_retrieval_comparison, (summary,), "retrieval.png"),
        (figures_script.figure_condition_gap, (summary,), "gap.png"),
        (figures_script.figure_failure_modes, (failures,), "failures.png"),
        (figures_script.figure_caption_examples, (captions,), "captions.png"),
    ]
    for function, args, name in cases:
        out = tmp_path / name
        assert function(*args, out) is True
        assert out.exists() and out.stat().st_size > 1000, f"{function.__name__} wrote nothing"


def test_retrieval_figure_skips_rows_missing_a_recall_value(figures_script, tmp_path):
    pytest.importorskip("matplotlib")

    payload = {
        "systems": [
            {"system": "complete", "R@1": 0.1, "R@5": 0.2, "R@10": 0.3},
            {"system": "no_r@5", "R@1": 0.1},
        ]
    }
    assert figures_script.figure_retrieval_comparison(payload, tmp_path / "r.png") is True
    # Nothing at all to plot means an explicit False, not an empty PNG.
    assert figures_script.figure_retrieval_comparison(
        {"systems": []}, tmp_path / "empty.png"
    ) is False


def test_failure_figure_normalises_to_shares(figures_script, tmp_path):
    pytest.importorskip("matplotlib")

    out = tmp_path / "f.png"
    assert figures_script.figure_failure_modes(
        {"category_counts": {"a": 3, "b": 1}}, out
    ) is True
    assert out.exists()


def test_figures_recover_the_condition_labels_from_the_delta_key(figures_script, tmp_path):
    """The label pair is encoded in the key, so no order may be assumed."""
    pytest.importorskip("matplotlib")

    payload = {
        "comparison": {
            "metrics": {
                "R@1": {
                    "per_condition": {
                        "zero_shot": {"estimate": 0.1, "ci_low": 0.05, "ci_high": 0.15},
                        "fine_tuned": {"estimate": 0.2, "ci_low": 0.15, "ci_high": 0.25},
                        "delta_zero_shot_minus_fine_tuned": {
                            "estimate": -0.1, "ci_low": -0.15, "ci_high": -0.05,
                        },
                    }
                }
            }
        }
    }
    assert figures_script.figure_condition_gap(payload, tmp_path / "g.png") is True


def test_collect_artefacts_picks_up_every_expected_file(figures_script, tmp_path):
    (tmp_path / "retrieval_summary.json").write_text(
        '{"systems": []}', encoding="utf-8"
    )
    (tmp_path / "captions_zero_shot_evaluation.json").write_text(
        '{"captions": []}', encoding="utf-8"
    )
    (tmp_path / "failures_gemma4_e2b_zero_shot_dense.json").write_text(
        '{"category_counts": {}}', encoding="utf-8"
    )

    summary, captions, failures = figures_script.collect_artefacts([tmp_path])
    assert summary is not None
    assert set(captions) == {"zero_shot"}
    assert failures is not None


def test_collect_artefacts_reports_nothing_when_the_directory_is_empty(figures_script, tmp_path):
    summary, captions, failures = figures_script.collect_artefacts([tmp_path])
    assert summary is None
    assert captions == {}
    assert failures is None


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
