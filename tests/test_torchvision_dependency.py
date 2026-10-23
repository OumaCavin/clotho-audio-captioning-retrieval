"""Tests for the torchvision dependency.

``transformers`` builds the Gemma 4 processor by importing the Gemma 4 image
processor, and the image processor imports ``torchvision.transforms.v2`` at
module level:

    from torchvision.transforms.v2 import functional as tvF

The import is unconditional, so ``AutoProcessor.from_pretrained`` cannot
resolve ``Gemma4Processor`` without torchvision. transformers reports the
failure one level above the cause::

    ModuleNotFoundError: No module named 'torchvision'
    ...
    Could not import module 'Gemma4Processor'. Are this object's requirements defined correctly?

That is what job 57903 died on, nineteen seconds into the captioning stage,
after the preflight had passed, all four checkpoints had been found in the
cache and all 8,089 WAV files had been found on disk. The message names the
processor and not the package, so it reads as a broken model rather than as a
missing dependency, and it arrives in a job that has already proved it can
reach its data.

The fix is not only the install. A package that is declared once and checked
nowhere is one release away from the same failure, so the dependency is
pinned in four places: the ``gpu`` extra, the setup script, the version
floors that run before the model is loaded, and the environment verifier that
imports the processor by name. These tests check all four, because the
failure mode this project keeps meeting is a fix that lives in one file.

Every torchvision release pins its torch exactly, and 0.22.1 is the release
that pairs with torch 2.7.1. The wheels therefore have to come from the
same PyTorch index as torch and torchaudio, and the range is the patch line
rather than an open one: torchvision 0.23 pins a different torch.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SETUP_SCRIPT = ROOT / "setup_chui.sh"
NOTEBOOK = ROOT / "notebooks" / "clotho_audio_captioning_retrieval.ipynb"

#: The documents that tell the reader how to repair an environment.
DOCUMENTS = (
    ROOT / "README.md",
    ROOT / "docs" / "setup.md",
    ROOT / "docs" / "chui.md",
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
def verifier():
    return _load_script("verify_environment")


@pytest.fixture(scope="module")
def captioning_model():
    """The module that loads the captioner and checks the version floors."""
    from clotho_retrieval.captioning import model

    return model


def _setup_source() -> str:
    return SETUP_SCRIPT.read_text(encoding="utf-8")


def _logical_lines(text: str) -> list[str]:
    """The shell commands, with backslash continuations joined into one line.

    A pip call written over four lines is one call, and it is the whole call
    that has to carry the index and the three packages.
    """
    return text.replace("\\\n", " ").splitlines()


def _install_calls(text: str) -> list[str]:
    """Every pip_install install command in the script."""
    return [
        line.strip()
        for line in _logical_lines(text)
        if line.strip().startswith("pip_install install")
    ]


def _torch_install_call() -> str:
    """The one pip call that installs torch.

    There has to be exactly one. A second call that installs torch would be
    able to put a different build on the cluster than the one the guard
    checks, and the guard would still pass.
    """
    calls = [call for call in _install_calls(_setup_source()) if "torch==" in call]
    assert len(calls) == 1, f"expected one call that installs torch, found {len(calls)}"
    return calls[0]


def _gpu_extra() -> list[str]:
    """The requirements of the gpu extra, as they are written.

    The extra is read as text rather than through ``tomllib``, because the
    project supports Python 3.10 and ``tomllib`` arrived in 3.11. A test
    that cannot be imported on a supported interpreter is a test that does
    not run on all of them.
    """
    entries: list[str] = []
    inside = False
    for line in (ROOT / "pyproject.toml").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not inside:
            inside = stripped == "gpu = ["
            continue
        if stripped == "]":
            break
        entry = stripped.rstrip(",")
        if entry.startswith('"') and entry.endswith('"'):
            entries.append(entry[1:-1])
    assert entries, "the gpu extra could not be read out of pyproject.toml"
    return entries


def _entry(entry: str) -> tuple[str, str]:
    """The name and the range of a requirement entry.

    "torchvision>=0.22.1,<0.22.99" becomes ("torchvision", "0.22.1,<0.22.99").
    """
    name, _, range_ = entry.partition(">=")
    return name.strip(), range_.strip()


def _notebook_install_commands() -> list[str]:
    """Every pip install command in the notebook, with continuations joined.

    The command and the comment above it are separate things. A cell whose
    comment explains that torchvision is needed and whose install command
    does not name it is exactly the failure this has to catch, so the
    comment is not what is searched.
    """
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    commands: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "pip install" not in source:
            continue
        for line in source.replace("\\\n", " ").splitlines():
            line = line.strip()
            if line.startswith("!pip install"):
                commands.append(line)
    return commands


def _section(text: str, heading: str) -> str:
    """The text of a section, from its heading to the next heading of any level.

    The repair command has to be in the repair section and not somewhere
    else in the document, so a command quoted in the troubleshooting table
    does not stand in for it.
    """
    start = text.find(heading)
    if start < 0:
        return ""
    rest = text[start + len(heading):]
    end = rest.find("\n#")
    return rest[:end] if end >= 0 else rest


def _installed(versions: dict[str, str]):
    """A stand-in for ``importlib.metadata.version`` over a fixed table.

    A package that is not in the table is reported as not installed, which is
    what ``importlib.metadata`` does for a package that is not there.
    """

    def lookup(name: str) -> str:
        try:
            return versions[name]
        except KeyError:
            raise importlib.metadata.PackageNotFoundError(name) from None

    return lookup


# -- the extra --------------------------------------------------------------


def test_the_gpu_extra_declares_torchvision() -> None:
    """The extra names the package the processor imports.

    Without this the install completes cleanly, the preflight passes, and the
    captioning stage dies nineteen seconds in.
    """
    names = {name for name, _ in map(_entry, _gpu_extra())}
    assert "torchvision" in names, "the gpu extra does not declare torchvision"


def test_the_gpu_extra_caps_torchvision_on_the_patch_line() -> None:
    """The range is the patch line that pairs with the torch in use.

    Every torchvision release pins its torch exactly, so an open range would
    let pip resolve a torchvision built for a different torch. The upper
    bound is what keeps that from happening.
    """
    ranges = dict(map(_entry, _gpu_extra()))
    assert "torchvision" in ranges, "the gpu extra does not declare torchvision"
    lower, _, upper = ranges["torchvision"].partition(",")
    assert lower == "0.22.1", f"the floor is {lower}, expected 0.22.1"
    assert upper == "<0.22.99", f"the ceiling is {upper}, expected <0.22.99"


def test_the_gpu_extra_declares_torch_and_torchvision_together() -> None:
    """Both packages are in the same extra.

    torchvision pins torch exactly, so a reader who installs one of them
    without the other gets a wheel that does not match.
    """
    names = {name for name, _ in map(_entry, _gpu_extra())}
    assert {"torch", "torchvision"} <= names, "torch and torchvision are not both in the gpu extra"


# -- the version floors -----------------------------------------------------


def test_the_floor_is_the_same_number_everywhere(captioning_model) -> None:
    """The constant, the extra, the script and the notebook agree.

    Four places name a version, and a version that differs between them is a
    version that one of them will install anyway.
    """
    from clotho_retrieval import constants

    floor = constants.MIN_TORCHVISION_VERSION
    assert floor == "0.22.1", f"the floor is {floor}, expected 0.22.1"

    ranges = dict(map(_entry, _gpu_extra()))
    assert ranges.get("torchvision", "").startswith(floor), (
        "the gpu extra does not use the floor the constants module declares"
    )
    assert f'TORCHVISION_VERSION="${{TORCHVISION_VERSION:-{floor}}}"' in _setup_source(), (
        "setup_chui.sh does not use the floor the constants module declares"
    )
    notebook = NOTEBOOK.read_text(encoding="utf-8")
    assert f"torchvision>={floor}" in notebook, (
        "the notebook does not use the floor the constants module declares"
    )


def test_a_missing_torchvision_is_reported_before_the_model_is_loaded(
    captioning_model, monkeypatch
) -> None:
    """The floor catches the package that is not installed.

    The point of the floor is the timing. The failure it replaces happens
    after the dataset stage, inside the captioning stage, in a job that has
    already passed a preflight which checked torch and transformers.
    """
    versions = {"transformers": "5.20.2", "peft": "0.19.0", "trl": "1.4.0"}
    monkeypatch.setattr(importlib.metadata, "version", _installed(versions))
    with pytest.raises(RuntimeError) as caught:
        captioning_model.check_dependency_versions()
    message = str(caught.value)
    assert "torchvision" in message, f"the message does not name torchvision: {message}"
    assert "0.22.1" in message, f"the message does not name the floor: {message}"


def test_a_torchvision_below_the_floor_is_reported(captioning_model, monkeypatch) -> None:
    """A release that pairs with a different torch is refused.

    torchvision 0.21.0 is built against torch 2.6, so installing it into this
    environment produces an import error deep inside the processor.
    """
    versions = {
        "transformers": "5.20.2",
        "peft": "0.19.0",
        "trl": "1.4.0",
        "torchvision": "0.21.0",
    }
    monkeypatch.setattr(importlib.metadata, "version", _installed(versions))
    with pytest.raises(RuntimeError) as caught:
        captioning_model.check_dependency_versions()
    message = str(caught.value)
    assert "torchvision" in message, f"the message does not name torchvision: {message}"
    assert "0.21.0" in message, f"the message does not name the version found: {message}"


def test_a_torchvision_at_the_floor_is_accepted(captioning_model, monkeypatch) -> None:
    """The release the install asks for clears the floor."""
    versions = {
        "transformers": "5.20.2",
        "peft": "0.19.0",
        "trl": "1.4.0",
        "torchvision": "0.22.1",
    }
    monkeypatch.setattr(importlib.metadata, "version", _installed(versions))
    found = captioning_model.check_dependency_versions()
    assert found["torchvision"] == (0, 22, 1)


def test_a_torchvision_with_a_local_label_clears_the_floor(
    captioning_model, monkeypatch
) -> None:
    """The CUDA build of the release clears the floor.

    The wheel on the cluster is ``0.22.1+cu126``, and a parser that read the
    local label as part of the version would report the floor as unmet.
    """
    versions = {
        "transformers": "5.20.2",
        "peft": "0.19.0",
        "trl": "1.4.0",
        "torchvision": "0.22.1+cu126",
    }
    monkeypatch.setattr(importlib.metadata, "version", _installed(versions))
    found = captioning_model.check_dependency_versions()
    assert found["torchvision"] == (0, 22, 1)


# -- the setup script -------------------------------------------------------


def test_the_torch_install_call_carries_torchvision() -> None:
    """torch, torchaudio and torchvision are installed in one call.

    One call means one index and one resolution, so the three cannot end up
    built against different versions of each other.
    """
    call = _torch_install_call()
    assert "torchvision==" in call, f"the torch call does not install torchvision: {call}"
    assert "torchaudio==" in call, f"the torch call does not install torchaudio: {call}"


def test_the_torch_call_installs_from_the_pytorch_index() -> None:
    """The wheels come from the PyTorch index, and only from it.

    The default PyPI build of torchvision is a different build from the
    cu126 one that torch is installed as, and mixing the two produces an
    undefined symbol rather than a missing package. An extra index would let
    pip pick either.
    """
    call = _torch_install_call()
    assert '--index-url "${PYTORCH_INDEX_URL}"' in call, (
        f"the torch call does not use the PyTorch index: {call}"
    )
    assert "--extra-index-url" not in call, (
        f"the torch call adds a second index, which lets pip pick a wheel that "
        f"was not built against this torch: {call}"
    )


def test_the_cuda_build_of_torchvision_is_installed_before_the_project() -> None:
    """The indexed wheel is installed before the editable install.

    The editable install asks for the gpu extra, and the extra names
    torchvision without an index. Run before the indexed call, it would put
    the default PyPI wheel on the cluster; run after, pip finds the cu126
    one already there and leaves it alone.
    """
    source = _setup_source()
    indexed = source.index('"torch==${TORCH_VERSION}"')
    editable = source.index('-e ".[gpu,retrieval,dev]"')
    assert indexed < editable, (
        "the editable install runs before the PyTorch-index call, so the gpu extra "
        "installs the default PyPI wheel of torchvision"
    )


def test_the_constraints_cap_torchvision_on_the_patch_line() -> None:
    """The constraints file keeps every later pip call on the same release.

    The editable install, the metric packages and the tooling all run after
    the indexed call, and each of them names a package that could pull a
    different torchvision in. The constraints are what stop it.
    """
    source = _setup_source()
    assert "torchvision>=${TORCHVISION_VERSION},<${TORCHVISION_VERSION%.*}.99" in source, (
        "setup_chui.sh does not cap torchvision on its patch line in the constraints"
    )


def test_the_setup_script_checks_that_torch_kept_its_cuda_build() -> None:
    """The install is checked for the build it asked for.

    Adding a package to the call that installs torch is exactly what can
    replace the CUDA build with the default one. The environment that results
    imports cleanly and then fails on the GPU with a message about a missing
    CUDA runtime, which is a long way from the install that caused it.
    """
    source = _setup_source()
    assert "torch.version.cuda" in source, (
        "setup_chui.sh does not check that torch still has a CUDA build"
    )
    assert "has no CUDA build" in source, (
        "setup_chui.sh does not fail when torch loses its CUDA build"
    )


def test_the_setup_script_checks_the_version_of_torch_it_installed() -> None:
    """The guard compares the installed version with the requested one.

    A build check alone is not enough: a different patch of the same series
    is still a different wheel, and the pairing is what the install is for.
    """
    source = _setup_source()
    assert re.search(
        r'case\s+"\$\{TORCH_INSTALLED\}"\s+in\s+"\$\{TORCH_VERSION\}"\*\)',
        source,
    ), "setup_chui.sh does not compare the installed torch with the requested one"


# -- the environment verifier ------------------------------------------------


def test_the_verifier_imports_the_gemma4_processor_by_name(verifier) -> None:
    """The verifier imports the module whose import is the failing one.

    Importing torchvision on its own proves that torchvision is installed.
    Importing the processor proves the thing that actually has to work.
    """
    assert verifier.GEMMA4_PROCESSING == "transformers.models.gemma4.processing_gemma4"


def test_the_verifier_names_torchvision_in_the_captioning_modules(verifier) -> None:
    """torchvision is a module the verifier imports.

    A missing torchvision is then reported as a missing torchvision, with the
    name of the package in it, instead of surfacing as an ImportError from
    the middle of a metric run.
    """
    assert "torchvision" in verifier.CAPTIONING_MODULES


def test_the_verifier_reports_the_torchvision_version(verifier) -> None:
    """The report says which torchvision is installed.

    The reader who is told the environment is sound should not have to ask
    which release was chosen.
    """
    reported = dict(verifier.installed_versions(verifier.REPORTED_DISTRIBUTIONS))
    assert "torchvision" in reported, "the verifier does not report the torchvision version"


def test_a_processor_that_cannot_be_imported_names_torchvision(verifier, monkeypatch) -> None:
    """The failure is reported with the name of the package that is missing.

    This is the whole point of importing the processor by name. transformers
    says "Could not import module 'Gemma4Processor'", and the reader is sent
    looking at the model rather than at the dependency.
    """

    def fake_import(name: str):
        if name == verifier.GEMMA4_PROCESSING:
            return None, "ModuleNotFoundError: No module named 'torchvision'"
        return object(), None

    monkeypatch.setattr(verifier, "_import", fake_import)
    problems = verifier.check_imports()
    matching = [problem for problem in problems if verifier.GEMMA4_PROCESSING in problem]
    assert matching, f"the failure to import the processor is not reported: {problems}"
    assert any("torchvision" in problem for problem in matching), (
        f"the report does not name the package that is missing: {matching}"
    )


# -- the notebook -----------------------------------------------------------


def test_the_notebook_installs_torchvision_next_to_torch() -> None:
    """The Colab install command names both packages.

    The notebook installs with ``--upgrade``, so naming torch alone lets pip
    replace it underneath a torchvision that was built for the old one, and
    the failure is an undefined symbol rather than a missing package.

    The search is over the install command and not over the cell, because a
    comment that explains the need for torchvision is not an install of it.
    """
    commands = _notebook_install_commands()
    assert commands, "the notebook has no pip install command"
    matching = [command for command in commands if "torchvision" in command]
    assert matching, "no notebook pip install command names torchvision"
    assert "torch>=" in matching[0], (
        "the notebook names torchvision but not the torch it pairs with"
    )


def test_the_notebook_pins_the_torch_that_torchvision_pairs_with() -> None:
    """The torch in the notebook is the one torchvision 0.22.1 is built for.

    torchvision 0.22.1 declares ``torch==2.7.1``, and a looser torch floor
    lets the resolver choose a torch that the torchvision wheel was not
    built against.
    """
    matching = [
        command for command in _notebook_install_commands() if "torchvision" in command
    ]
    assert matching, "no notebook pip install command names torchvision"
    assert "torch>=2.7.1" in matching[0], (
        "the notebook does not pin the torch that torchvision 0.22.1 pairs with"
    )


# -- the documents ----------------------------------------------------------


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_the_documents_name_torchvision(path: Path) -> None:
    """The repair path is written down.

    The reader whose environment was built before this fix has to be told
    which package is missing and which command installs it, and the document
    they find first is the one they follow.
    """
    text = path.read_text(encoding="utf-8")
    assert "torchvision" in text, f"{path.name} does not mention torchvision"


def test_the_cluster_document_gives_the_command_that_installs_it() -> None:
    """The cluster document names the command, not just the package.

    The environment on the cluster is built already, so the reader needs a
    command that repairs it rather than a note that a package is missing.
    The command has to be in the repair section: one quoted in the
    troubleshooting table does not tell the reader what to type.
    """
    text = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    section = _section(text, "### Repairing an environment that was built before this")
    assert section, "docs/chui.md has no section on repairing an environment"
    assert re.search(r"pip install[^\n]*torchvision", section), (
        "the repair section does not give a pip install command for torchvision"
    )
    assert "download.pytorch.org" in section, (
        "the repair section does not say which index the torchvision wheel comes from"
    )
