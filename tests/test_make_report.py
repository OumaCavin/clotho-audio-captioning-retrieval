"""Tests for the one-command report build.

The report is the deliverable, and it is assembled from two kinds of thing:
the numbers the pipeline measured and the panels it drew. This script puts
both together from one read of the artefacts, so the two cannot come from
different runs.

What is tested here is that promise and the two ways it can break. The
numbers can drift from the artefacts, and the panels can be missing from the
disk even though the report names them. A report with either fault is worse
than no report, because it reads as though it had been measured, so both
have to fail loudly.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

sys.path.insert(0, str(ROOT / "src"))

from clotho_retrieval.analysis.report_tables import BLOCKS, markers  # noqa: E402

CLIPS = [f"clip_{index:03d}" for index in range(12)]
SYSTEMS = ["gemma4_e2b_zero_shot_dense", "gemma4_e2b_fine_tuned_dense"]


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
def report_script():
    return _load_script("make_report")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _interval() -> dict:
    return {
        "estimate": 0.25,
        "ci_low": 0.15,
        "ci_high": 0.35,
        "confidence_level": 0.95,
        "n_resamples": 200,
        "n_units": 12,
        "unit": "clip",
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


def _write_artefacts(results: Path) -> None:
    """Write the artefacts the figures and the tables are built from."""
    results.mkdir(parents=True, exist_ok=True)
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
            },
        )
    _write_retrieval_runs(results)


def _ranks(best: int, worst: int) -> list[int]:
    """Ranks that alternate between a good and a bad position.

    The alternation gives the bootstrap over clips something to resample, so
    the interval describes the clips rather than one lucky query.
    """
    return [
        best + (index % 3) if index % 2 == 0 else worst - (index % 3)
        for index in range(len(CLIPS))
    ]


def _write_retrieval_runs(results: Path) -> None:
    """Write the per-condition retrieval evaluations the tables read.

    Both conditions are evaluated on the same clips, which is what makes the
    contrast between them a paired comparison rather than two separate ones.
    """
    for condition, best, worst in (("zero_shot", 8, 40), ("fine_tuned", 3, 20)):
        dense = f"gemma4_e2b_{condition}_dense"
        bm25 = f"gemma4_e2b_{condition}_bm25"
        ranks = {dense: _ranks(best, worst), bm25: _ranks(best + 3, worst + 4)}
        _write_json(
            results / f"retrieval_{condition}_evaluation.json",
            {
                "systems": [],
                "rows": [],
                "ranks": ranks,
                "query_clip_ids": {name: list(CLIPS) for name in ranks},
            },
        )


def _write_caption_metrics_only(results: Path) -> None:
    """Write only the caption scores, as a directory that holds part of a run."""
    results.mkdir(parents=True, exist_ok=True)
    for condition in ("zero_shot", "fine_tuned"):
        _write_json(
            results / f"caption_metrics_{condition}_evaluation.json",
            {
                "condition": condition,
                "metrics": {"BLEU1": 0.31, "BLEU4": 0.08, "ROUGE_L": 0.22, "CIDEr": 0.44},
            },
        )


def _report_text(panels: tuple[str, ...] = ()) -> str:
    """A report carrying the generated blocks the writer fills in.

    The panels come after the blocks, so that filling the numbers in does
    not overwrite them.
    """
    parts = ["# The report\n"]
    for name in BLOCKS:
        begin, end = markers(name)
        parts.append(f"{begin}\n{end}\n")
    for panel in panels:
        parts.append(f"![{panel}](figures/{panel})\n")
    return "\n".join(parts)


def _write_report(path: Path, panels: tuple[str, ...] = ()) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_report_text(panels), encoding="utf-8")
    return path


def _argv(results: Path, report: Path, *extra: str) -> list[str]:
    return [
        "make_report.py",
        "--results",
        str(results),
        "--training",
        str(results / "no-training"),
        "--report",
        str(report),
        *extra,
    ]


def test_one_command_writes_the_figures_and_the_tables(
    report_script, tmp_path, monkeypatch
):
    """The report's panels and its numbers come from one read of the artefacts.

    They used to be two commands, and the order between them mattered: a
    run that drew the figures and did not fill the tables left a report
    whose panels and whose numbers came from different runs. One command
    cannot do that.
    """
    pytest.importorskip("matplotlib")
    results = tmp_path / "results"
    _write_artefacts(results)
    report = _write_report(tmp_path / "reports" / "report.md")

    monkeypatch.setattr(sys, "argv", _argv(results, report))
    assert report_script.main() == 0

    text = report.read_text(encoding="utf-8")
    for name in BLOCKS:
        begin, end = markers(name)
        body = text.split(begin)[1].split(end)[0].strip()
        assert body, f"the {name} table was left empty"

    figures = tmp_path / "reports" / "figures"
    assert (figures / "retrieval_comparison.png").exists()
    assert (figures / "eda_report.json").exists()


def test_the_command_fails_when_the_report_shows_a_panel_that_is_not_on_disk(
    report_script, tmp_path, monkeypatch
):
    """A panel the report names and the disk does not hold is a broken link.

    The tables can all be correct and the report still be wrong, because a
    reader who follows the reference finds nothing. The check has to catch
    that, or the report is a claim about figures rather than a record of
    them.
    """
    pytest.importorskip("matplotlib")
    results = tmp_path / "results"
    _write_artefacts(results)
    report = _write_report(
        tmp_path / "reports" / "report.md",
        panels=("retrieval_comparison.png", "a_panel_nobody_drew.png"),
    )

    monkeypatch.setattr(sys, "argv", _argv(results, report))
    assert report_script.main() == 1


def test_the_check_fails_on_a_report_whose_numbers_are_stale(
    report_script, tmp_path, monkeypatch
):
    """A number edited by hand out of step with the artefacts is a stale report.

    The check is the gate: it has to notice that the report and the
    artefacts disagree, and it has to do so without writing anything.
    """
    results = tmp_path / "results"
    _write_artefacts(results)
    report = _write_report(tmp_path / "reports" / "report.md")
    text = report.read_text(encoding="utf-8")
    begin, end = markers("captioning")
    report.write_text(
        text.replace(begin, f"{begin}\n| CIDEr | 0.99 |\n").replace(end, end),
        encoding="utf-8",
    )
    before = report.read_text(encoding="utf-8")

    monkeypatch.setattr(sys, "argv", _argv(results, report, "--check"))
    assert report_script.main() == 1
    assert report.read_text(encoding="utf-8") == before


def test_the_check_writes_nothing(report_script, tmp_path, monkeypatch):
    """A check that rewrites the report is not a check.

    The point of the gate is to say whether the committed report still
    matches the artefacts. If the run that answers that question also
    changes the answer, the gate is worth nothing.
    """
    results = tmp_path / "results"
    _write_artefacts(results)
    report = _write_report(tmp_path / "reports" / "report.md")
    before = report.read_text(encoding="utf-8")

    monkeypatch.setattr(sys, "argv", _argv(results, report, "--check"))
    report_script.main()

    assert report.read_text(encoding="utf-8") == before
    assert not (tmp_path / "reports" / "figures").exists()


def test_the_figures_go_where_the_report_reads_them(report_script, tmp_path, monkeypatch):
    """The report's panels resolve against the report's own directory.

    The panels are named ``figures/<name>.png`` and the report sits in
    ``reports/``, so they resolve against ``reports/figures/``. Writing them
    anywhere else leaves the deliverable pointing at nothing, which is
    exactly what happened when they went to the top-level scratch
    directory.
    """
    pytest.importorskip("matplotlib")
    results = tmp_path / "results"
    _write_artefacts(results)
    report = _write_report(
        tmp_path / "reports" / "report.md",
        panels=("retrieval_comparison.png",),
    )

    monkeypatch.setattr(sys, "argv", _argv(results, report))
    assert report_script.main() == 0

    panel = report.parent / "figures" / "retrieval_comparison.png"
    assert panel.exists(), "the panel was not written where the report reads it"


def _report_with_measurements(report_script, tmp_path, monkeypatch) -> Path:
    """A report whose tables hold the numbers a full run produced.

    The report is built from the complete set of artefacts, so the retrieval
    and the contrast tables carry intervals and differences rather than the
    empty states.
    """
    pytest.importorskip("matplotlib")
    results = tmp_path / "results"
    _write_artefacts(results)
    report = _write_report(tmp_path / "reports" / "report.md")
    monkeypatch.setattr(sys, "argv", _argv(results, report))
    assert report_script.main() == 0
    return report


def test_the_command_refuses_to_replace_measured_numbers_with_nothing(
    report_script, tmp_path, monkeypatch
):
    """A rebuild from part of a run must not take the measurements away.

    The generator never invents a number, so it writes *not measured* for
    everything it cannot find. That is the right thing to print in a report
    built from a directory that holds only the caption scores, and the wrong
    thing to print over a report that a full run already filled in: the
    retrieval intervals, the compute cost and the failure analysis are the
    deliverable, and they would be gone without a word of warning.
    """
    report = _report_with_measurements(report_script, tmp_path, monkeypatch)
    before = report.read_text(encoding="utf-8")

    partial = tmp_path / "partial"
    _write_caption_metrics_only(partial)

    monkeypatch.setattr(sys, "argv", _argv(partial, report))
    assert report_script.main() == 1
    assert report.read_text(encoding="utf-8") == before


def test_the_force_flag_writes_the_smaller_set_anyway(
    report_script, tmp_path, monkeypatch
):
    """The refusal is a default, not a wall.

    There are runs where the smaller set is what is wanted: a report that
    has to describe a partial evaluation, or a table that is being rebuilt
    from scratch. ``--force`` is how the person running it says so.
    """
    report = _report_with_measurements(report_script, tmp_path, monkeypatch)

    partial = tmp_path / "partial"
    _write_caption_metrics_only(partial)

    monkeypatch.setattr(sys, "argv", _argv(partial, report, "--force"))
    assert report_script.main() == 0

    text = report.read_text(encoding="utf-8")
    begin, end = markers("retrieval")
    body = text.split(begin)[1].split(end)[0]
    assert "not run" in body, "the forced rebuild did not write the smaller set"


def test_the_check_says_when_the_artefacts_would_take_measurements_away(
    report_script, tmp_path, monkeypatch
):
    """The gate has to name the reason the report is wrong.

    A stale table and a table that would lose its numbers are different
    faults, and the second one is the dangerous one: nothing looks wrong
    until the numbers are gone.
    """
    report = _report_with_measurements(report_script, tmp_path, monkeypatch)
    before = report.read_text(encoding="utf-8")

    partial = tmp_path / "partial"
    _write_caption_metrics_only(partial)

    monkeypatch.setattr(sys, "argv", _argv(partial, report, "--check"))
    assert report_script.main() == 1
    assert report.read_text(encoding="utf-8") == before
