"""Tests for the dedicated audio-text reference.

The report reserves a row for the dedicated audio-text model: the one system in
the study that reads the waveform instead of a caption, and therefore the
reference the caption-based rows are read against. Three things have to hold
for that row to mean anything.

The evaluation has to write it under the name the report reads. It did not. The
evaluation derived the name from the checkpoint identifier and wrote
``clap_clap-htsat-unfused`` while the report reserved ``clap_dense``, so the
row the reader was promised stayed empty, the numbers appeared under a second
name, and the report stated that a system had not been run when it had.

It has to be measured once rather than once per condition. It reads the
waveform and never sees a caption, so it does not depend on the condition;
measuring it per arm encoded the whole gallery twice and billed the stage
twice for the same number.

And the report has to say which of the two happened. Whether the row holds
numbers is a fact about the run and not about the method, so it is read from
the artefacts and written under the table rather than stated in prose.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

sys.path.insert(0, str(ROOT / "src"))

from clotho_retrieval.analysis.report_tables import (  # noqa: E402
    REPORTED_SYSTEMS,
    BootstrapSettings,
    retrieval_table,
)
from clotho_retrieval.constants import CLAP_SYSTEM_NAME  # noqa: E402
from clotho_retrieval.data.clotho import (  # noqa: E402
    ClothoItem,
    ClothoSplit,
    iter_query_caption_pairs,
)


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


# -- the name the two sides agree on -----------------------------------------


def test_the_report_reserves_the_row_the_evaluation_writes_to() -> None:
    """One name, one constant, both sides.

    The report reads the row by name and the evaluation writes it by name.
    Two spellings of one system produce an empty row and a duplicate one, and
    a duplicate row is the kind of thing a reader does not notice.
    """
    assert CLAP_SYSTEM_NAME == "clap_dense"
    assert CLAP_SYSTEM_NAME in REPORTED_SYSTEMS
    assert sum(1 for name in REPORTED_SYSTEMS if name == CLAP_SYSTEM_NAME) == 1


# -- the evaluation ----------------------------------------------------------


def _split(count: int = 6) -> ClothoSplit:
    """A split of the right shape, without any audio on disk."""
    items = [
        ClothoItem(
            file_name=f"clip_{index:03d}.wav",
            split="evaluation",
            captions=("A caption for the clip", "Another caption for it"),
        )
        for index in range(count)
    ]
    return ClothoSplit(name="evaluation", items=items)


class _StandInAudioTextEncoder:
    """An encoder that gives every clip its own dimension.

    The audio embedding of a clip is its unit vector and the text embedding of
    a query is the unit vector of the clip the query came from, so every query
    retrieves its own clip first. What the test is about is the name the
    result is recorded under, but a stand-in that produced no signal at all
    would let a broken ranking pass unnoticed.
    """

    def __init__(self, split: ClothoSplit) -> None:
        self.split = split
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def encode_audio(self, paths) -> np.ndarray:
        return np.eye(len(self.split.file_names))

    def encode_text(self, texts) -> np.ndarray:
        position = {clip: index for index, clip in enumerate(self.split.file_names)}
        pairs = list(iter_query_caption_pairs(self.split))
        embeddings = np.zeros((len(pairs), len(self.split.file_names)))
        for index, (clip, _) in enumerate(pairs):
            embeddings[index, position[clip]] = 1.0
        return embeddings


def test_the_evaluation_is_recorded_under_the_name_the_report_reads(tmp_path) -> None:
    """The row the reader was promised has to be the row the run fills."""
    from clotho_retrieval.retrieval.evaluate import evaluate_clap

    split = _split()
    evaluation = evaluate_clap(
        split,
        tmp_path,
        encoder=_StandInAudioTextEncoder(split),
    )
    assert evaluation.system == CLAP_SYSTEM_NAME
    assert evaluation.system == "clap_dense"
    # The score is checked as well, because a stand-in that ranked nothing
    # would still carry the right name.
    assert evaluation.metrics.recall_at_k[1] == 1.0


def test_the_evaluation_does_not_name_the_row_after_the_checkpoint(tmp_path) -> None:
    """The name is not derived from the model identifier.

    Deriving it produced ``clap_clap-htsat-unfused``, which no row in the
    report was reading, and the numbers landed under a name nobody looked for.
    """
    from clotho_retrieval.retrieval.evaluate import evaluate_clap

    split = _split()
    evaluation = evaluate_clap(
        split,
        tmp_path,
        encoder=_StandInAudioTextEncoder(split),
        model_name="laion/clap-htsat-fused",
    )
    assert evaluation.system == CLAP_SYSTEM_NAME
    assert "clap-htsat" not in evaluation.system


# -- the report reads what the evaluation wrote ------------------------------


def _a_measured_artefact() -> dict:
    """A retrieval artefact holding the dedicated audio-text system."""
    ranks = [1] * 12
    clips = [f"clip_{index // 2:03d}.wav" for index in range(12)]
    return {
        "systems": [],
        "rows": [],
        "ranks": {CLAP_SYSTEM_NAME: ranks},
        "query_clip_ids": {CLAP_SYSTEM_NAME: clips},
    }


def test_the_row_is_filled_when_the_evaluation_holds_the_system() -> None:
    """The artefact the evaluation writes is the one the table reads."""
    from clotho_retrieval.analysis.artefacts import Artefacts

    artefacts = Artefacts()
    artefacts.retrieval_runs["zero_shot"] = _a_measured_artefact()
    lines = retrieval_table(artefacts, BootstrapSettings(n_resamples=100))
    rows = [line for line in lines if "clap" in line]
    assert len(rows) == 1, rows
    assert rows[0].count("[") == 3, rows[0]
    assert "not run" not in rows[0]


# -- the model is measured once ----------------------------------------------


class _FakeMetrics:
    """The one method the summary payload asks a metrics object for."""

    def summary_row(self) -> dict:
        return {"system": "fake"}


class _FakeEvaluation:
    """An evaluation of one system, with nothing in it but its name."""

    def __init__(self, system: str) -> None:
        self.system = system
        self.metrics = _FakeMetrics()
        self.ranks = np.zeros(0)
        self.query_clip_ids: list[str] = []


class _RecordingPipeline:
    """A pipeline that records what it was asked to evaluate.

    The retrieval is the part that cannot run here: it needs the encoder, the
    gallery and the waveforms. What the test is about is which arms are asked
    for the dedicated audio-text model, and that is decided before any of
    that work starts.
    """

    def __init__(self, config, caption_file: Path, output_dir: Path) -> None:
        self.config = config
        self.caption_file = caption_file
        self.output_dir = output_dir
        self.calls: list[dict] = []

    def caption_path(self, condition: str) -> Path:
        return self.caption_file

    def retrieve(
        self,
        caption_file: Path,
        *,
        condition: str,
        include_oracle: bool = True,
        include_bm25: bool = True,
        include_clap: bool = False,
    ):
        self.calls.append({"condition": condition, "include_clap": include_clap})
        system = f"gemma4_e2b_{condition}_dense"
        path = self.output_dir / f"retrieval_{condition}.json"
        return path, {system: _FakeEvaluation(system)}

    def write_cost_report(self, extra=None) -> Path:
        path = self.output_dir / "compute_cost.json"
        path.write_text("{}", encoding="utf-8")
        return path


def _run_the_evaluation_script(
    eval_script, monkeypatch, tmp_path, *, conditions: list[str], with_clap: bool
) -> list[dict]:
    """Run the evaluation entry point and return what each arm was asked for."""
    caption_file = tmp_path / "captions.json"
    caption_file.write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    config = SimpleNamespace(
        stats=SimpleNamespace(
            bootstrap_samples=10,
            confidence_level=0.95,
            seed=3407,
            unit_of_resampling="clip",
        ),
        retrieval=SimpleNamespace(
            recall_at=[1, 5, 10],
            map_at=[10],
            gallery_split="evaluation",
        ),
    )

    created: list[_RecordingPipeline] = []

    def make_pipeline(the_config):
        pipeline = _RecordingPipeline(the_config, caption_file, output_dir)
        created.append(pipeline)
        return pipeline

    monkeypatch.setattr(eval_script, "load_config", lambda path: config)
    monkeypatch.setattr(eval_script, "ExperimentPipeline", make_pipeline)
    monkeypatch.setattr(eval_script, "rebuild_summary", lambda *a, **k: {})
    monkeypatch.setattr(eval_script, "summary_rows", lambda summary: [])
    monkeypatch.setattr(eval_script, "comparison_rows", lambda summary: [])
    monkeypatch.setattr(
        eval_script,
        "ConditionArtefacts",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )

    argv = ["run_retrieval_eval.py", "--conditions", *conditions]
    if with_clap:
        argv.append("--with-clap")
    monkeypatch.setattr(sys, "argv", argv)

    assert eval_script.main() == 0
    assert len(created) == 1
    return created[0].calls


def test_the_model_is_measured_once_for_both_conditions(
    eval_script, monkeypatch, tmp_path
) -> None:
    """It does not depend on the condition, so it is measured once.

    Measuring it per arm encodes the whole gallery once per arm and bills the
    stage once per arm for a number that cannot differ between the arms.
    """
    calls = _run_the_evaluation_script(
        eval_script,
        monkeypatch,
        tmp_path,
        conditions=["zero_shot", "fine_tuned"],
        with_clap=True,
    )
    assert [call["condition"] for call in calls] == ["zero_shot", "fine_tuned"]
    assert [call["include_clap"] for call in calls] == [True, False]


def test_the_model_is_not_measured_when_it_was_not_asked_for(
    eval_script, monkeypatch, tmp_path
) -> None:
    """The flag is what turns the row on, and nothing else does."""
    calls = _run_the_evaluation_script(
        eval_script,
        monkeypatch,
        tmp_path,
        conditions=["zero_shot", "fine_tuned"],
        with_clap=False,
    )
    assert [call["include_clap"] for call in calls] == [False, False]


def test_a_single_condition_still_measures_the_model(
    eval_script, monkeypatch, tmp_path
) -> None:
    """One arm is still an arm, and the row is still wanted."""
    calls = _run_the_evaluation_script(
        eval_script,
        monkeypatch,
        tmp_path,
        conditions=["fine_tuned"],
        with_clap=True,
    )
    assert [call["include_clap"] for call in calls] == [True]
