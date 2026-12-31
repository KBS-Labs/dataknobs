"""The wheels are checked before the first upload, as their installers get them.

The packages here are two small ones built by hand: ``acme-app`` requires
``acme-base``. A scripted server stands in for PyPI, so nothing leaves the
machine, and ``uv`` really installs what it serves.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from dataknobs_common.testing import ScriptedHTTPServer
from tests._workspace import ROOT, load_bin_module

check_wheels = load_bin_module("check-wheels")

APP = "acme-app"
BASE = "acme-base"


def _package(
    root: Path,
    name: str,
    version: str,
    files: Mapping[str, str],
    requires: Sequence[str] = (),
    more: str = "",
) -> None:
    """A package's source, with ``files`` below its import package."""
    directory = root / "packages" / name.removeprefix("acme-")
    listed = ", ".join(f'"{line}"' for line in requires)
    for path, content in {"__init__.py": "", **files}.items():
        written = directory / "src" / name.replace("-", "_") / path
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_text(content, encoding="utf-8")
    (directory / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "{version}"\ndependencies = [{listed}]\n{more}',
        encoding="utf-8",
    )


def _wheel(
    root: Path, name: str, into: Path, without: Sequence[str] = (), requires: str | None = None
) -> Path:
    """The wheel a build of the package's source gives, leaving out ``without``."""
    workspace = check_wheels.Workspace(root)
    directory, project = workspace.projects[name]
    stem = f"{name.replace('-', '_')}-{project['version']}"
    lines = project["dependencies"] if requires is None else [requires]
    lines = lines + [
        f"{line}; extra == '{extra}'"
        for extra, extra_lines in project.get("optional-dependencies", {}).items()
        for line in extra_lines
    ]
    contents = {
        str(path.relative_to(directory / "src")): path.read_bytes()
        for path in sorted((directory / "src").rglob("*"))
        if path.is_file()
    }
    contents |= {
        f"{stem}.dist-info/METADATA": "\n".join(
            [
                "Metadata-Version: 2.1",
                f"Name: {name}",
                f"Version: {project['version']}",
                *(f"Provides-Extra: {e}" for e in project.get("optional-dependencies", {})),
                *(f"Requires-Dist: {line}" for line in lines),
                "",
            ]
        ).encode(),
        f"{stem}.dist-info/WHEEL": (
            b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    record = f"{stem}.dist-info/RECORD"
    held = {path: data for path, data in contents.items() if Path(path).name not in without}
    held[record] = "".join(f"{path},,\n" for path in [*held, record]).encode()
    into.mkdir(parents=True, exist_ok=True)
    built = into / f"{stem}-py3-none-any.whl"
    with zipfile.ZipFile(built, "w") as wheel:
        for path, data in held.items():
            wheel.writestr(path, data)
    return built


def _files(*paths: Path) -> list[dict[str, Any]]:
    """What a version's record says of the files it holds."""
    return [
        {
            "filename": path.name,
            "digests": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        }
        for path in paths
    ]


def _sdist(wheel: Path, content: str = "") -> Path:
    """Something to stand beside ``wheel`` as the source archive uploaded with it."""
    sdist = wheel.with_name(wheel.name.replace("-py3-none-any.whl", ".tar.gz"))
    sdist.write_text(content, encoding="utf-8")
    return sdist


def _publish(
    server: ScriptedHTTPServer,
    name: str,
    version: str,
    wheel: Path,
    headers: Mapping[str, str] | None = None,
) -> None:
    """Make the scripted index serve ``wheel``, and say it has the source archive."""
    data = wheel.read_bytes()
    with zipfile.ZipFile(wheel) as held:
        [path] = [n for n in held.namelist() if n.endswith("METADATA")]
        metadata = held.read(path).decode()
    prefix = "Requires-Dist: "
    requires = [
        line.removeprefix(prefix) for line in metadata.splitlines() if line.startswith(prefix)
    ]
    server.answer(
        "GET",
        f"/pypi/{name}/{version}/json",
        json={"info": {"requires_dist": requires or None}, "urls": _files(wheel, _sdist(wheel))},
    )
    link = f"/files/{wheel.name}#sha256={hashlib.sha256(data).hexdigest()}"
    server.answer(
        "GET",
        f"/simple/{name}/",
        body=f'<!DOCTYPE html><html><body><a href="{link}">{wheel.name}</a></body></html>',
        headers={"Content-Type": "text/html", **(headers or {})},
    )
    server.answer("*", f"/files/{wheel.name}", body=data)


@pytest.fixture
def index() -> Iterator[ScriptedHTTPServer]:
    with ScriptedHTTPServer() as server:
        yield server


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace whose app uses a name its base has."""
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "workspace"
    _package(root, BASE, "1.1.0", {"names.py": "NEW = 1\n"})
    _package(
        root,
        APP,
        "2.0.0",
        {"uses.py": "from acme_base.names import NEW\n", "data.yaml": "a: 1\n"},
        [f"{BASE}>=1.1.0"],
    )
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root


def _checker(
    root: Path, index: ScriptedHTTPServer, uploading: Sequence[str] = (APP, BASE), **options: Any
) -> Any:
    return check_wheels.Checker(
        wheels=check_wheels.Wheels(check_wheels.Workspace(root), root / "dist"),
        uploading=frozenset(uploading),
        index=check_wheels.Index(records=f"{index.url}/pypi", simple=f"{index.url}/simple"),
        **options,
    )


def _build(root: Path) -> None:
    for name in (APP, BASE):
        _wheel(root, name, root / "dist")


def test_packages_released_together_pass(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str]
) -> None:
    _build(root)

    assert check_wheels.run(_checker(root, index))
    assert "acme-app 2.0.0: 2 modules import" in capsys.readouterr().out


@pytest.mark.parametrize("lost", ["uses.py", "data.yaml"])
def test_a_wheel_missing_a_file_is_refused(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str], lost: str
) -> None:
    """Neither would be noticed by importing the modules the wheel has."""
    _build(root)
    _wheel(root, APP, root / "dist", without=[lost])

    assert not check_wheels.run(_checker(root, index))
    assert f"missing: acme_app/{lost}" in capsys.readouterr().out


def test_a_wheel_built_before_the_last_change_is_refused(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str]
) -> None:
    _build(root)
    (root / "packages/app/src/acme_app/uses.py").write_text("CHANGED = 1\n", encoding="utf-8")

    assert not check_wheels.run(_checker(root, index))
    assert "differs from the source: acme_app/uses.py" in capsys.readouterr().out


def test_a_wheel_with_an_older_pin_is_refused(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str]
) -> None:
    _build(root)
    _wheel(root, APP, root / "dist", requires=f"{BASE}>=1.0.0")

    assert not check_wheels.run(_checker(root, index))
    assert "requires something other than what pyproject.toml declares" in capsys.readouterr().out


def test_a_wheel_with_an_older_pin_in_an_extra_is_refused(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str]
) -> None:
    extra = '[project.optional-dependencies]\nmore = ["{}"]\n'
    _package(root, BASE, "1.1.0", {}, more=extra.format("packaging>=20"))
    _wheel(root, BASE, root / "dist")
    assert check_wheels.run(_checker(root, index, uploading=[BASE]))

    _package(root, BASE, "1.1.0", {}, more=extra.format("packaging>=21"))
    assert not check_wheels.run(_checker(root, index, uploading=[BASE]))
    assert "requires something other than what pyproject.toml declares" in capsys.readouterr().out


def test_an_extra_nobody_could_install_is_refused(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str]
) -> None:
    """No module fails to import for it: the extra is not what is installed."""
    _package(
        root, APP, "2.0.0", {}, more=f'[project.optional-dependencies]\nmore = ["{BASE}>=1.1.0"]\n'
    )
    _build(root)

    assert not check_wheels.run(_checker(root, index, uploading=[APP]))
    assert (
        "acme-app needs acme-base 1.1.0, which is not public and is not being uploaded"
        in capsys.readouterr().out
    )
    assert check_wheels.run(_checker(root, index))


def test_an_extra_reached_through_a_sibling_is_followed(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str]
) -> None:
    """``acme-app[more]`` asks for ``acme-base[deep]``, naming no version again."""
    _package(
        root,
        APP,
        "2.0.0",
        {},
        [f"{BASE}>=1.1.0"],
        more=f'[project.optional-dependencies]\nmore = ["{BASE}[deep]"]\n',
    )
    deep = '[project.optional-dependencies]\ndeep = ["acme-other>=3.0.0"]\n'
    _package(root, BASE, "1.1.0", {}, more=deep)
    _package(root, "acme-other", "3.0.0", {})
    _build(root)
    _wheel(root, "acme-other", root / "dist")

    assert not check_wheels.run(_checker(root, index))
    assert "acme-base needs acme-other 3.0.0, which is not public" in capsys.readouterr().out
    assert check_wheels.run(_checker(root, index, uploading=[APP, BASE, "acme-other"]))


def test_a_name_the_public_sibling_lacks_is_refused(
    root: Path, index: ScriptedHTTPServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The sibling here has the name, and its version is public without it."""
    _build(root)
    published = tmp_path / "published"
    _package(published, BASE, "1.1.0", {"names.py": "OLD = 1\n"})
    _publish(index, BASE, "1.1.0", _wheel(published, BASE, tmp_path / "public"))

    assert not check_wheels.run(_checker(root, index))
    out = capsys.readouterr().out
    assert "cannot import name 'NEW' from 'acme_base.names'" in out
    assert "acme-base 1.1.0: already on PyPI, nothing to upload" in out

    # The control: taking the sibling from the build is what hides it.
    assert check_wheels.run(_checker(root, index, local=True))


def test_a_module_the_public_sibling_lacks_is_refused(
    root: Path, index: ScriptedHTTPServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An extra may excuse a missing distribution, never part of a required one."""
    _build(root)
    published = tmp_path / "published"
    _package(published, BASE, "1.1.0", {"older.py": "OLD = 1\n"})
    _publish(index, BASE, "1.1.0", _wheel(published, BASE, tmp_path / "public"))

    assert not check_wheels.run(_checker(root, index))
    assert (
        "acme_app.uses: ModuleNotFoundError: No module named 'acme_base.names'"
        in capsys.readouterr().out
    )


def test_a_pin_admitting_a_version_without_the_name_is_refused(
    root: Path, index: ScriptedHTTPServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The version being uploaded has the name; the pin lets an older one in."""
    _package(
        root,
        APP,
        "2.0.0",
        {"uses.py": "from acme_base.names import NEW\n"},
        [f"{BASE}>=1.0.0"],
    )
    _build(root)
    published = tmp_path / "published"
    _package(published, BASE, "1.0.0", {"names.py": "OLD = 1\n"})
    _publish(index, BASE, "1.0.0", _wheel(published, BASE, tmp_path / "public"))

    assert not check_wheels.run(_checker(root, index))
    out = capsys.readouterr().out
    assert "cannot import name 'NEW' from 'acme_base.names'" in out
    assert "installed beside: acme-base==1.0.0" in out


def test_a_sibling_nobody_could_install_is_refused(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str]
) -> None:
    _build(root)

    assert not check_wheels.run(_checker(root, index, uploading=[APP]))
    assert (
        "acme-app needs acme-base 1.1.0, which is not public and is not being uploaded"
        in capsys.readouterr().out
    )


def test_an_undeclared_import_is_refused(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str]
) -> None:
    """``packaging`` is installed here, and not where the wheel goes."""
    _package(root, BASE, "1.1.0", {"names.py": "import packaging\nNEW = 1\n"})
    _build(root)

    assert not check_wheels.run(_checker(root, index, uploading=[BASE]))
    assert "acme_base.names: ModuleNotFoundError" in capsys.readouterr().out


def test_versions_already_public_are_not_said_to_have_passed(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, version in ((APP, "2.0.0"), (BASE, "1.1.0")):
        _publish(index, name, version, _wheel(root, name, root / "dist"))

    assert check_wheels.run(_checker(root, index))
    out = capsys.readouterr().out
    assert "Nothing to check" in out
    assert "✓" not in out


@pytest.mark.parametrize("public", ["wheel", "sdist"])
def test_a_half_uploaded_version_is_still_checked(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str], public: str
) -> None:
    """The other file is still to go up, so the version is not finished with."""
    wheel = _wheel(root, BASE, root / "dist")
    there = {"wheel": wheel, "sdist": _sdist(wheel)}[public]
    record = {"info": {"requires_dist": None}, "urls": _files(there)}
    index.answer("GET", f"/pypi/{BASE}/1.1.0/json", json=record)
    assert check_wheels.run(_checker(root, index, uploading=[BASE]))
    assert "✓ acme-base 1.1.0: 2 modules import" in capsys.readouterr().out

    # Built again from something else since the first file went up.
    (root / "packages/base/src/acme_base/names.py").write_text("NEWER = 1\n", encoding="utf-8")
    _sdist(_wheel(root, BASE, root / "dist"), content="newer")
    assert not check_wheels.run(_checker(root, index, uploading=[BASE]))
    assert f"{there.name} is already on PyPI with other contents" in capsys.readouterr().out


def test_an_index_that_does_not_answer_is_a_failure(
    root: Path, index: ScriptedHTTPServer, capsys: pytest.CaptureFixture[str]
) -> None:
    _build(root)
    index.answer("*", "*", status=503)

    assert not check_wheels.run(_checker(root, index))
    assert "PyPI did not say whether" in capsys.readouterr().out


def test_what_the_index_serves_can_be_checked(
    root: Path, index: ScriptedHTTPServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """After the upload. The published modules are tried, not the newer source's."""
    public = tmp_path / "public"
    _publish(index, BASE, "1.1.0", _wheel(root, BASE, public))
    _publish(index, APP, "2.0.0", _wheel(root, APP, public, without=["uses.py"]))
    assert check_wheels.run(_checker(root, index), published=True)
    assert "acme-app 2.0.0: 1 modules import" in capsys.readouterr().out

    index.answer("GET", f"/pypi/{APP}/2.0.0/json", status=404)
    assert not check_wheels.run(_checker(root, index), published=True)
    assert (
        "not on the index: acme_app-2.0.0-py3-none-any.whl, acme_app-2.0.0.tar.gz"
        in capsys.readouterr().out
    )


def test_a_version_uploaded_a_moment_ago_is_found(
    root: Path, index: ScriptedHTTPServer, tmp_path: Path
) -> None:
    """``uv`` may keep a package's list of versions for as long as the index says."""
    kept = {"Cache-Control": "max-age=600"}
    _package(root, BASE, "1.0.0", {})
    _publish(index, BASE, "1.0.0", _wheel(root, BASE, tmp_path / "public"), kept)
    assert check_wheels.run(_checker(root, index, uploading=[BASE]), published=True)

    _package(root, BASE, "1.1.0", {})
    _publish(index, BASE, "1.1.0", _wheel(root, BASE, tmp_path / "public"), kept)
    assert check_wheels.run(_checker(root, index, uploading=[BASE]), published=True)


def test_the_imported_code_does_not_get_the_publishing_token(
    root: Path,
    index: ScriptedHTTPServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UV_PUBLISH_TOKEN", "not-a-real-token")
    refuses = "import os\nassert not [n for n in os.environ if 'PUBLISH' in n]\nNEW = 1\n"
    _package(root, BASE, "1.1.0", {"names.py": refuses})
    _build(root)

    assert check_wheels.run(_checker(root, index))


# -- the script that uploads --------------------------------------------------

#: Answers for ``uv``: the check exits as told, and an upload is only written down.
STUB_UV = """#!/bin/bash
case "$*" in
    "run --all-packages python "*check-wheels.py*) shift 4; echo "check $*" >> "$UV_LOG"; exit "$CHECK_EXIT" ;;
    "run python "*) shift 2; exec "$REAL_PYTHON" "$@" ;;
    publish*) echo "publish $(basename "${@: -1}")" >> "$UV_LOG" ;;
    build*) echo "build" >> "$UV_LOG" ;;
    *) echo "unexpected: uv $*" >&2; exit 99 ;;
esac
"""

UPLOADS = ["publish dataknobs_base-1.0.0.tar.gz", "publish dataknobs_app-1.0.0.tar.gz"]


@pytest.fixture
def publish(tmp_path: Path) -> Any:
    """Runs a copy of ``publish-pypi.sh`` with a ``uv`` that uploads nothing."""
    checkout = tmp_path / "checkout"
    (checkout / "bin").mkdir(parents=True)
    for script in ("publish-pypi.sh", "package-discovery.sh", "changed-packages.py"):
        shutil.copy2(ROOT / "bin" / script, checkout / "bin" / script)
    (checkout / "dist").mkdir()
    for name, requires in (("base", ""), ("app", '"dataknobs-base>=1.0.0"')):
        (checkout / "packages" / name).mkdir(parents=True)
        (checkout / "packages" / name / "pyproject.toml").write_text(
            f'[project]\nname = "dataknobs-{name}"\nversion = "1.0.0"\n'
            f"dependencies = [{requires}]\n",
            encoding="utf-8",
        )
        for suffix in ("-py3-none-any.whl", ".tar.gz"):
            (checkout / "dist" / f"dataknobs_{name}-1.0.0{suffix}").touch()
    stub = tmp_path / "stub" / "uv"
    stub.parent.mkdir()
    stub.write_text(STUB_UV, encoding="utf-8")
    stub.chmod(0o755)
    log = tmp_path / "uv.log"

    def run(answers: str, check_exit: int) -> tuple[int, list[str]]:
        log.write_text("", encoding="utf-8")
        result = subprocess.run(
            [str(checkout / "bin" / "publish-pypi.sh")],
            input=answers,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env={
                "PATH": f"{stub.parent}{os.pathsep}{os.environ['PATH']}",
                "HOME": str(tmp_path),
                "UV_PUBLISH_TOKEN": "not-a-real-token",
                "UV_LOG": str(log),
                "CHECK_EXIT": str(check_exit),
                "REAL_PYTHON": sys.executable,
            },
        )
        assert "unexpected: uv" not in result.stderr, result.stderr
        return result.returncode, log.read_text(encoding="utf-8").splitlines()

    return run


@pytest.mark.parametrize("answers", ["1\n", "2\n", "4\ny\ny\n"], ids=["built", "build", "select"])
def test_nothing_is_uploaded_when_the_check_fails(publish: Any, answers: str) -> None:
    status, calls = publish(answers, check_exit=1)

    assert status == 1
    assert [call for call in calls if call != "build"] == ["check base app"]


@pytest.mark.parametrize("answers", ["1\n", "2\n", "4\ny\ny\n"], ids=["built", "build", "select"])
def test_the_check_comes_before_every_upload(publish: Any, answers: str) -> None:
    status, calls = publish(answers, check_exit=0)

    assert status == 0
    assert [call for call in calls if call != "build"] == ["check base app", *UPLOADS]


def test_only_the_selected_packages_are_checked_and_uploaded(publish: Any) -> None:
    assert publish("4\ny\nn\n", check_exit=0) == (0, ["check base", UPLOADS[0]])
    assert publish("4\nn\nn\n", check_exit=0) == (0, [])
