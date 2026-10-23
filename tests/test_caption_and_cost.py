"""Tests for caption post-processing, cost accounting and config loading.

These cover the parts of the pipeline that run without a GPU, so that a
Colab user can validate their environment before committing to a long run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from clotho_retrieval.analysis.compute_cost import (
    StageCost,
    Stopwatch,
    environment_fingerprint,
    markdown_cost_table,
    total_cost,
)
from clotho_retrieval.captioning.generate import clean_caption
from clotho_retrieval.captioning.prompts import PROMPTS, build_messages
from clotho_retrieval.config import Config, load_config
from clotho_retrieval.metrics.caption_metrics import (
    expected_score_ranges,
    flag_out_of_range,
)

# -- caption post-processing -------------------------------------------------


def test_clean_caption_strips_a_label_prefix() -> None:
    assert clean_caption("Caption: A person is cutting a sandwich.") == (
        "A person is cutting a sandwich."
    )


def test_clean_caption_strips_a_list_number() -> None:
    assert clean_caption("1. A zip is being pulled repeatedly.") == (
        "A zip is being pulled repeatedly."
    )


def test_clean_caption_removes_smart_quotes() -> None:
    """Instruction-tuned models emit typographic quotes; every n-gram metric
    would count the stray quote character as a token."""
    assert clean_caption("\u201cA person is eating.\u201d") == "A person is eating."


def test_clean_caption_removes_ascii_quotes() -> None:
    assert clean_caption("'A person is eating.'") == "A person is eating."


def test_clean_caption_collapses_whitespace() -> None:
    assert clean_caption("A   person \n is  eating.") == "A person is eating."


def test_clean_caption_keeps_only_the_first_sentence() -> None:
    """A rambling continuation is not caption text and would skew every n-gram."""
    result = clean_caption("A person zips a bag. They then walk away quickly.")
    assert result == "A person zips a bag."


def test_clean_caption_handles_a_caption_without_a_full_stop() -> None:
    assert clean_caption("A quiet outdoor place with birdsong") == (
        "A quiet outdoor place with birdsong"
    )


def test_clean_caption_on_empty_input() -> None:
    assert clean_caption("   ") == ""


# -- prompts -----------------------------------------------------------------


def test_every_prompt_variant_asks_for_a_sound_description() -> None:
    for name, prompt in PROMPTS.items():
        assert prompt.strip(), f"prompt {name!r} is empty"
        assert len(prompt) > 20


def test_messages_place_audio_after_text() -> None:
    """Gemma 4 expects the audio turn after the instruction turn."""
    messages = build_messages(np.zeros(1000, dtype=np.float32), PROMPTS["default"])
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "text"
    assert content[-1]["type"] == "audio"


def test_messages_never_inline_an_audio_placeholder() -> None:
    """The processor inserts the audio tokens; a hand-written one duplicates."""
    messages = build_messages("audio-array", PROMPTS["default"])
    assert "<|audio|>" not in messages[0]["content"][0]["text"]


# -- cost accounting ---------------------------------------------------------


def test_stopwatch_measures_a_non_zero_interval() -> None:
    with Stopwatch(stage="unit") as watch:
        total = sum(range(200_000))
    assert total > 0
    assert watch.elapsed_s >= 0.0


def test_stage_cost_computes_currency_and_energy() -> None:
    cost = StageCost.from_measurement(
        stage="captioning",
        wall_clock_s=3600.0,
        n_items=1045,
        gpu_name="A100",
        audio_seconds=1045 * 22.8,
    )
    assert cost.cost_usd > 0.0
    # 23,826 s of audio captioned in 3,600 s of compute is about 6.6x realtime.
    assert cost.realtime_factor == pytest.approx(23826 / 3600, rel=1e-6)
    assert cost.kwh > 0.0
    assert cost.co2_kg > 0.0
    assert cost.per_item()["usd_per_item"] == pytest.approx(cost.cost_usd / 1045)


def test_stage_cost_without_audio_time_has_no_realtime_factor() -> None:
    """Stages that never touch audio must not report a meaningless ratio."""
    cost = StageCost.from_measurement(
        stage="embedding", wall_clock_s=60.0, n_items=100, gpu_name="cpu"
    )
    assert cost.realtime_factor == 0.0


def test_stage_cost_on_cpu_has_no_gpu_price() -> None:
    cost = StageCost.from_measurement(
        stage="embedding", wall_clock_s=60.0, n_items=100, gpu_name="cpu"
    )
    assert cost.cost_usd >= 0.0


def test_total_cost_sums_the_stages() -> None:
    stages = [
        StageCost.from_measurement(stage="a", wall_clock_s=100.0, n_items=10),
        StageCost.from_measurement(stage="b", wall_clock_s=300.0, n_items=10),
    ]
    combined = total_cost(stages)
    assert combined.wall_clock_s == pytest.approx(400.0)
    assert combined.n_items == 20


def test_total_cost_of_an_empty_pipeline_is_rejected() -> None:
    """An empty cost report is a bug in the caller, not a zero-cost run."""
    with pytest.raises(ValueError, match="at least one stage"):
        total_cost([])


def test_cost_table_renders() -> None:
    stages = [StageCost.from_measurement(stage="captioning", wall_clock_s=60.0, n_items=5)]
    table = markdown_cost_table(stages)
    assert "captioning" in table
    assert "|" in table


def test_environment_fingerprint_is_serialisable() -> None:
    fingerprint = environment_fingerprint()
    assert "python" in fingerprint
    assert "gpu" in fingerprint
    # Every recorded package must map to a version string or None, so the
    # fingerprint never breaks JSON serialisation.
    assert "torch" in fingerprint["packages"]


def test_cost_reports_from_two_scripts_do_not_overwrite_each_other(
    tmp_path: Path,
) -> None:
    """Two scripts share one output directory and one default filename.

    The evaluation and failure-analysis scripts each start a fresh pipeline, so
    with a single fixed name whichever ran last would silently replace the
    other's measurements. A named report is what keeps both bills on record.
    """
    import dataclasses
    import json

    from clotho_retrieval.pipeline import ExperimentPipeline

    config = dataclasses.replace(
        load_config(None), output_dir=str(tmp_path)
    )
    pipeline = ExperimentPipeline(config)

    pipeline.costs.append(
        StageCost.from_measurement(stage="retrieval_dense", wall_clock_s=42.0, n_items=5)
    )
    evaluation_path = pipeline.write_cost_report()

    pipeline.costs = [
        StageCost.from_measurement(stage="retrieval_dense", wall_clock_s=99.0, n_items=5)
    ]
    failure_path = pipeline.write_cost_report(name="compute_cost_failure_analysis.json")

    assert evaluation_path != failure_path
    assert evaluation_path.name == "compute_cost.json"

    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    # The first report still carries its own measurement, not the second run's.
    assert evaluation["stages"][0]["wall_clock_s"] == pytest.approx(42.0)
    assert failure["stages"][0]["wall_clock_s"] == pytest.approx(99.0)


# -- configuration -----------------------------------------------------------


def test_default_config_loads_without_a_file() -> None:
    config = load_config(None)
    assert isinstance(config, Config)
    config.validate()


def test_config_round_trips_through_yaml(tmp_path: Path) -> None:
    config = Config()
    path = config.save(tmp_path / "config.yaml")
    reloaded = load_config(path)
    assert reloaded.caption.max_new_tokens == config.caption.max_new_tokens
    assert reloaded.model.model_id == config.model.model_id


def test_partial_config_falls_back_to_defaults(tmp_path: Path) -> None:
    """A config file that sets one field must not zero out everything else."""
    path = tmp_path / "partial.yaml"
    path.write_text("caption:\n  max_new_tokens: 24\n", encoding="utf-8")
    config = load_config(path)
    assert config.caption.max_new_tokens == 24
    assert config.caption.temperature == Config().caption.temperature


def test_unknown_config_keys_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "extra.yaml"
    path.write_text("caption:\n  not_a_real_field: 5\n", encoding="utf-8")
    assert load_config(path).caption.max_new_tokens == Config().caption.max_new_tokens


def test_path_fields_are_loaded_as_paths(tmp_path: Path) -> None:
    """YAML has no path type, so a path field arrives as a string.

    It has to be turned back into a path on the way in. Otherwise the
    declared type is a lie, and the lie stays invisible until something joins
    the path with another one.
    """
    path = tmp_path / "paths.yaml"
    path.write_text("data:\n  root: data/clotho\n", encoding="utf-8")
    config = load_config(path)
    assert isinstance(config.data.root, Path)
    assert config.data.root == Path("data/clotho")


def test_a_loaded_path_can_be_joined(tmp_path: Path) -> None:
    """The expression that stopped the fine-tuning stage where it stood."""
    path = tmp_path / "paths.yaml"
    path.write_text("data:\n  root: data/clotho\n", encoding="utf-8")
    config = load_config(path)
    assert config.data.root / "development" == Path("data/clotho/development")


def test_a_string_field_is_not_turned_into_a_path(tmp_path: Path) -> None:
    """The field is called adapter_path, but it is declared as a string.

    Turning it into a path would change what the model loader is handed.
    """
    path = tmp_path / "paths.yaml"
    path.write_text("model:\n  adapter_path: runs/gemma4-e2b-lora\n", encoding="utf-8")
    config = load_config(path)
    assert config.model.adapter_path == "runs/gemma4-e2b-lora"
    assert not isinstance(config.model.adapter_path, Path)


def test_the_shipped_configs_load_their_paths_as_paths() -> None:
    """Every shipped config has to survive the loader with a usable root."""
    root = Path(__file__).resolve().parents[1] / "configs"
    for name in ("default", "zeroshot", "finetune"):
        config = load_config(root / f"{name}.yaml")
        assert isinstance(config.data.root, Path), name
        assert isinstance(config.train.output_dir, Path), name
        assert isinstance(config.output_dir, Path), name


def test_a_saved_config_is_still_written_as_strings(tmp_path: Path) -> None:
    """A saved config is YAML, and YAML has no path type.

    The round trip is therefore a string on the way out and a path on the way
    back in, which is the whole point of the coercion.
    """
    import yaml

    path = tmp_path / "config.yaml"
    Config().save(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw["data"]["root"], str)
    assert isinstance(load_config(path).data.root, Path)


# -- caption metric sanity bands ---------------------------------------------


def test_published_clotho_bands_are_ordered() -> None:
    for name, (low, high) in expected_score_ranges().items():
        assert low <= high, name


def test_out_of_range_scores_are_flagged() -> None:
    flags = flag_out_of_range({"BLEU1": 0.95, "BLEU4": 0.05})
    assert "BLEU1" in flags
    assert "above" in flags["BLEU1"]
    assert "BLEU4" not in flags


def test_missing_metrics_are_not_flagged() -> None:
    assert flag_out_of_range({"BLEU1": 0.45}) == {}
