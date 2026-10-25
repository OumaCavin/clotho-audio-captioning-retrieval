"""Tests for the Colab notebook.

The notebook is a deliverable in its own right: it is the one thing a reader
can run to reproduce the study on a machine they have never seen. That makes
it worth testing the way the package is tested. A notebook that has stopped
being runnable is invisible to a suite that only imports the package, and it
fails at the end of a GPU run rather than at the start of one.

The checks here are structural rather than behavioural. The notebook cannot
be executed in the test suite without a GPU and a seven-gigabyte dataset, but
nearly every way it can be wrong is visible in its source: a script it runs
that no longer exists, a config it names that has been renamed, a line of
Python that does not parse, a cell whose storage form has lost its line
endings and now renders as a single line in the notebook interface.

Each test names the failure it is about, because a notebook is read by
people rather than by a test runner, and a test that fails with
``AssertionError`` and no explanation is a test that gets deleted.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "clotho_audio_captioning_retrieval.ipynb"

#: A quoted file name in the notebook's source.
_SCRIPT = re.compile(r'"([A-Za-z0-9_]+\.py)"')
_CONFIG = re.compile(r'"([A-Za-z0-9_]+\.ya?ml)"')
#: A line that is an IPython escape rather than Python.
_MAGIC = re.compile(r"^\s*[!%]")
#: The characters a Chinese text is written with. The deliverable is English.
_CJK = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")


def _document() -> dict:
    """The notebook document."""
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _cells() -> list[dict]:
    """The cells of the notebook."""
    return list(_document()["cells"])


def _source(cell: dict) -> str:
    """The text of a cell."""
    source = cell.get("source", [])
    return source if isinstance(source, str) else "".join(source)


def _notebook_text() -> str:
    """The whole notebook as one string."""
    return "\n".join(_source(cell) for cell in _cells())


def _python_only(text: str) -> str:
    """The cell's Python, with the IPython escape blocks taken out.

    The install cells are shell calls and the shell calls continue onto the
    next line with a backslash. Removing them leaves the rest of the cell,
    which is Python and is worth parsing.
    """
    lines = text.splitlines()
    kept: list[str] = []
    index = 0
    while index < len(lines):
        if _MAGIC.match(lines[index]):
            while index < len(lines) and lines[index].rstrip().endswith("\\"):
                index += 1
            index += 1
            continue
        kept.append(lines[index])
        index += 1
    return "\n".join(kept)


# -- the document ------------------------------------------------------------
def test_the_notebook_is_a_notebook():
    """The file is a notebook document and not a script with a .ipynb name."""
    document = _document()
    assert document["nbformat"] >= 4
    assert document["cells"], "the notebook has no cells"
    for index, cell in enumerate(document["cells"]):
        assert cell["cell_type"] in {"code", "markdown", "raw"}, index
        assert "source" in cell, index


def test_every_cell_keeps_its_line_endings():
    """A cell is stored as a list of lines, and each line keeps its newline.

    The notebook interface renders a cell from this list. A cell whose
    source has lost its line endings is stored in a way the interface does
    not expect: the cell shows up as one long line, or as nothing at all,
    and the reader cannot tell which of the two a broken cell is.
    """
    for index, cell in enumerate(_cells()):
        source = cell.get("source")
        assert isinstance(source, list), f"cell {index} stores its source as a string"
        for item in source:
            assert "\n" not in item[:-1], f"cell {index} stores more than one line per entry"
        for position, item in enumerate(source[:-1]):
            assert item.endswith("\n"), f"cell {index}, line {position} lost its newline"
        if source:
            assert not source[-1].endswith("\n"), f"cell {index} ends with a newline"


def test_every_code_cell_is_valid_python():
    """A cell that does not parse is a cell that fails when it is run.

    The install cells are shell escapes rather than Python, so they are
    taken out first. What is left is parsed, because a cell that mixes an
    escape with real Python is exactly the kind that breaks quietly.
    """
    for index, cell in enumerate(_cells()):
        if cell["cell_type"] != "code":
            continue
        python = _python_only(_source(cell))
        if not python.strip():
            continue
        try:
            ast.parse(python)
        except SyntaxError as error:
            raise AssertionError(f"cell {index} does not parse: {error}") from error


# -- what the notebook points at ---------------------------------------------
def test_every_script_the_notebook_names_exists():
    """The notebook must not call a script the repository does not have.

    The figures used to be drawn by a script of their own, and that script
    was folded into the report builder. A notebook that still called it
    would fail in the middle of a GPU run, after the hours it had already
    spent.
    """
    named = set(_SCRIPT.findall(_notebook_text()))
    assert named, "the notebook names no script at all"
    for name in sorted(named):
        assert (ROOT / "scripts" / name).is_file(), f"scripts/{name} does not exist"


def test_every_config_the_notebook_names_exists():
    """The notebook must not name a configuration the repository does not have."""
    named = set(_CONFIG.findall(_notebook_text()))
    assert named, "the notebook names no configuration at all"
    for name in sorted(named):
        assert (ROOT / "configs" / name).is_file(), f"configs/{name} does not exist"


def test_the_notebook_clones_the_repository_it_names():
    """The clone URL has to be the repository, or the notebook clones nothing."""
    text = _notebook_text()
    assert "https://github.com/OumaCavin/clotho-audio-captioning-retrieval.git" in text


# -- how the notebook runs the pipeline --------------------------------------
def test_the_repository_directory_is_a_path():
    """The paths are joined with ``/``, so the directory has to be a Path.

    A string joined with ``/`` is a TypeError, and it is a TypeError in the
    cell that sets the notebook up rather than in the cell that uses it, so
    the reader finds out several cells later which line was wrong.
    """
    for line in _notebook_text().splitlines():
        if line.startswith("REPO_DIR") and "=" in line:
            assert "Path(" in line, f"REPO_DIR is not a Path: {line.strip()}"
            return
    raise AssertionError("the notebook never assigns REPO_DIR")


def test_the_notebook_does_not_change_its_working_directory():
    """Every stage runs from the workspace, and the kernel never moves.

    The paths in a configuration are relative, and a configuration is read
    against the working directory of whatever reads it. Changing the
    working directory of the notebook's own kernel is what made the stages
    write to one tree and the notebook read from another.
    """
    text = _notebook_text()
    assert "os.chdir" not in text
    assert "cwd=str(WORKSPACE)" in text


def test_the_notebook_keeps_its_own_cost_report_out_of_the_results_tree():
    """The report builder adds the cost reports up, so a second one counts twice.

    The builder reads every ``compute_cost*.json`` under the results
    directory and sums the stages in them. The notebook writes its own copy
    of the cost report so that the reader has the numbers in one file, and
    that copy has to sit outside the results tree or the captioning and the
    retrieval are each counted twice in the report's cost table.
    """
    writes = re.findall(r"notebook_costs\s*=\s*([^\n]+)", _notebook_text())
    assert writes, "the notebook writes no cost report of its own"
    for expression in writes:
        assert '"results"' not in expression, expression
        assert '"notebook"' in expression, expression


def test_the_notebook_builds_the_report_from_the_prose_and_the_artefacts():
    """The report is written by the one command that draws the panels too.

    The tables of the report come from the artefacts and the prose comes
    from the repository, so the two have to be kept apart: the tables are
    emptied first and filled in afterwards, or the rebuild would be
    refused by the guard for replacing the numbers of an earlier run.
    """
    text = _notebook_text()
    assert "make_report.py" in text
    assert "blank_blocks" in text
    assert '"reports"' in text and "report.md" in text


def test_the_archive_walks_the_directories_it_copies():
    """The archive holds the files, not the directories that hold them.

    The per-condition artefacts sit under ``results/zeroshot`` and
    ``results/finetuned``, so a one-level glob would archive two empty
    directories and none of the artefacts in them.
    """
    text = _notebook_text()
    assert "rglob" in text
    assert "zipfile" in text


# -- the language of the deliverable -----------------------------------------
def test_the_notebook_is_written_in_english():
    """No line of the notebook is in another script.

    The report and the notebook are read by people who do not read every
    language, and a line in a script that is not the document's own is a
    defect a reviewer should catch rather than a reader.
    """
    for index, cell in enumerate(_cells()):
        for line in _source(cell).splitlines():
            assert not _CJK.search(line), f"cell {index} holds a non-English line"
