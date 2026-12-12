"""Keep local requirements aligned with the release lock and verify CI workflows.

CI installs the hash-pinned ``requirements-release.txt`` plus
``requirements-dev.txt`` so it tests the dependency graph that releases ship,
while local development (``pip install -r requirements.txt``) uses
``requirements.txt``. For packages whose releases change what the tests
measure, any drift in ``requirements.txt`` would still diverge locally:
PySide6 6.12 narrowed ``QStyle.sizeFromContents(CT_SpinBox)`` by 16 px, which
broke widget snapshots while the shipped build was unchanged, and a
minor-version cap still let installs float to 6.11.3. So PySide6 is pinned
exactly and librosa is capped at the locked minor version (issue #154). The
workflow tests also verify the CI lock install order, that the Windows and
Linux locks agree, that actions and downloaded tools are pinned, and the
Partner Center workflow environment/input-handling guards.
"""

from __future__ import annotations

import re
from importlib import metadata
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

import scripts.check_ytdlp_lock_age as lock_age_script

_ROOT = Path(__file__).resolve().parent.parent

# Packages pinned to exactly the locked version.
_LOCKED_EXACT = ("PySide6", "onnxruntime-windowsml")
# Packages whose range must stay on the locked minor version.
_LOCKED_MINOR = ("librosa", "yt-dlp-ejs")


def _floating_requirements() -> dict[str, Requirement]:
    """Parse requirements.txt into requirements keyed by lowercase name."""
    parsed = {}
    for line in (_ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            requirement = Requirement(line)
            parsed[requirement.name.lower()] = requirement
    return parsed


def _requirement(name: str) -> Requirement:
    requirement = _floating_requirements().get(name.lower())
    assert requirement is not None, f"{name} missing from requirements.txt"
    return requirement


def _locked_version(name: str) -> Version:
    """Return the version requirements-release.txt pins for *name*."""
    text = (_ROOT / "requirements-release.txt").read_text()
    match = re.search(
        rf"^{re.escape(name.lower())}==(\S+)", text, re.MULTILINE
    )
    assert match, f"{name} is not pinned in requirements-release.txt"
    return Version(match.group(1))


def _lock_pins(filename: str) -> dict[str, str]:
    """Every ``name==version`` pin in a pip-compile lock."""
    text = (_ROOT / filename).read_text(encoding="utf-8")
    return dict(re.findall(r"^([a-z0-9._-]+)==(\S+)", text, re.MULTILINE))


def _workflow(name: str) -> dict:
    return yaml.safe_load(
        (_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("name", _LOCKED_EXACT)
def test_requirement_pins_the_locked_version(name):
    requirement = _requirement(name)
    locked = _locked_version(name)
    assert str(requirement.specifier) == f"=={locked}", (
        f"requirements.txt {requirement} must be {name}=={locked}, the "
        f"version requirements-release.txt ships. Move both together."
    )


def test_onnxruntime_distributions_do_not_collide():
    """Each platform installs exactly one ``onnxruntime`` import package."""
    requirements = _floating_requirements()
    lock = (_ROOT / "requirements-release.txt").read_text()
    assert "onnxruntime-directml" not in requirements
    assert not re.search(r"^onnxruntime-directml==", lock, re.MULTILINE)
    assert not re.search(r"^onnxruntime==", lock, re.MULTILINE)
    windows = {"sys_platform": "win32"}
    linux = {"sys_platform": "linux"}
    assert requirements["onnxruntime-windowsml"].marker.evaluate(windows)
    assert not requirements["onnxruntime-windowsml"].marker.evaluate(linux)
    assert requirements["onnxruntime"].marker.evaluate(linux)
    assert not requirements["onnxruntime"].marker.evaluate(windows)


@pytest.mark.parametrize("name", _LOCKED_MINOR)
def test_floating_range_stays_on_the_locked_minor(name):
    requirement = _requirement(name)
    locked = _locked_version(name)
    next_minor = Version(f"{locked.major}.{locked.minor + 1}.0")
    beyond = (
        next_minor,
        Version(f"{locked.major}.{locked.minor + 1}.99"),
        Version(f"{locked.major + 1}.0.0"),
    )

    assert requirement.specifier.contains(locked, prereleases=True), (
        f"requirements.txt {requirement} excludes the locked {name} {locked}"
    )
    admitted = [
        str(v) for v in beyond
        if requirement.specifier.contains(v, prereleases=True)
    ]
    assert not admitted, (
        f"requirements.txt {requirement} lets CI install {name} "
        f"{', '.join(admitted)}, but users get the locked {locked}. Cap it "
        f"below {next_minor} and lift the cap together with the release lock."
    )


def test_ci_workflow_installs_release_lock_then_dev_extras():
    workflow = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    for job_name in ("test", "slow-model-test"):
        steps = workflow["jobs"][job_name]["steps"]
        setup_step = next(
            step for step in steps
            if str(step.get("uses", "")).startswith("actions/setup-python")
        )
        cache_paths = str(setup_step.get("with", {}).get("cache-dependency-path", ""))
        assert "requirements-release.txt" in cache_paths, (
            f"{job_name} should cache requirements-release.txt"
        )
        assert "requirements-dev.txt" in cache_paths, (
            f"{job_name} should cache requirements-dev.txt"
        )

        install_step = next(
            step for step in steps
            if step.get("name") == "Install dependencies"
        )
        run_script = install_step["run"]
        release_cmd = "pip install --require-hashes -r requirements-release.txt"
        dev_cmd = "pip install -r requirements-dev.txt"
        assert release_cmd in run_script, (
            f"{job_name} must install hashed requirements-release.txt"
        )
        assert dev_cmd in run_script, (
            f"{job_name} must install requirements-dev.txt"
        )
        assert run_script.index(release_cmd) < run_script.index(dev_cmd), (
            f"{job_name} must install release lock before dev extras"
        )
        assert "-r requirements.txt" not in run_script, (
            f"{job_name} must not install unlocked requirements.txt"
        )


def test_release_locks_pin_the_same_versions():
    """The AppImage ships what the Windows build ships, platform aside.

    The Linux lock is compiled on Linux, seeded from the Windows lock
    (docs/DEVELOPMENT.md), so every package both locks share has one
    version. ONNX Runtime is the deliberate exception: Windows ships
    onnxruntime-windowsml and Linux mainline onnxruntime, each at the
    version requirements.txt pins.
    """
    windows = _lock_pins("requirements-release.txt")
    linux = _lock_pins("requirements-release-linux.txt")
    assert "onnxruntime-windowsml" not in linux
    assert "onnxruntime" not in windows
    assert f"=={linux['onnxruntime']}" == str(
        _requirement("onnxruntime").specifier
    ), "requirements-release-linux.txt must pin requirements.txt's onnxruntime"
    windows_only = windows.keys() - linux.keys()
    assert windows_only <= {
        "colorama", "onnxruntime-windowsml", "pefile", "pywin32-ctypes",
    }, f"Missing from the Linux lock: {sorted(windows_only)}"
    for name in ("pyinstaller", "pyside6", "yt-dlp", "yt-dlp-ejs"):
        assert name in linux, f"{name} is not pinned in the Linux lock"
    drift = {
        name: (windows[name], linux[name])
        for name in windows.keys() & linux.keys()
        if windows[name] != linux[name]
    }
    assert not drift, (
        f"The release locks disagree (Windows, Linux): {drift}. Recompile "
        "requirements-release-linux.txt from the Windows lock."
    )


def test_ci_linux_job_installs_linux_lock_then_dev_extras():
    job = _workflow("ci.yml")["jobs"]["test-linux"]
    assert job["runs-on"] == _workflow("release.yml")["jobs"]["build-linux"][
        "runs-on"
    ]
    install = next(
        step for step in job["steps"]
        if step.get("name") == "Install dependencies"
    )["run"]
    release_cmd = (
        "pip install --require-hashes -r requirements-release-linux.txt"
    )
    dev_cmd = "pip install -r requirements-dev.txt"
    assert release_cmd in install
    assert install.index(release_cmd) < install.index(dev_cmd)
    assert "-r requirements.txt" not in install


def test_linux_release_job_installs_the_lock_and_tests_before_packaging():
    job = _workflow("release.yml")["jobs"]["build-linux"]
    assert job["runs-on"] == "ubuntu-22.04"
    steps = job["steps"]
    names = [step.get("name", "") for step in steps]
    install = steps[names.index("Install dependencies")]["run"]
    assert install.strip() == (
        "python -m pip install --require-hashes -r "
        "requirements-release-linux.txt"
    )
    tests = steps[names.index("Run fast tests")]
    assert 'pytest -m "not slow and not hardware"' in tests["run"]
    assert names.index("Run Ruff") < names.index("Build executable")
    assert names.index("Start headless PulseAudio") < names.index(
        "Run fast tests"
    )
    assert names.index("Run fast tests") < names.index("Build executable")
    glibc = steps[names.index("Check the glibc floor")]["run"]
    assert "scripts/check_glibc_floor.py build/AppDir --max 2.35" in glibc
    assert names.index("Build AppImage") < names.index("Check the glibc floor")
    assert names.index("Check the glibc floor") < names.index(
        "Attach Linux assets to GitHub Release"
    )


def test_workflows_pin_every_action_to_a_commit():
    """A tag can be moved; a commit cannot. Release jobs hold secrets."""
    for path in sorted((_ROOT / ".github" / "workflows").glob("*.yml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in workflow["jobs"].items():
            for step in job.get("steps", []):
                uses = step.get("uses")
                if uses is None or uses.startswith("./"):
                    continue
                assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", uses), (
                    f"{path.name} {job_name}: {uses} is not pinned to a "
                    "commit SHA"
                )


def test_release_downloads_are_pinned_and_checksummed():
    release = (_ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8",
    )
    appimage = (_ROOT / "scripts" / "build_appimage.sh").read_text(
        encoding="utf-8",
    )
    for text in (release, appimage):
        assert "/LATEST/" not in text
        assert "/continuous/" not in text
    jobs = _workflow("release.yml")["jobs"]
    for job_name, step_name in (
        ("build", "Publish to itch.io"),
        ("build-linux", "Publish Linux to itch.io"),
    ):
        step = next(
            s for s in jobs[job_name]["steps"] if s.get("name") == step_name
        )
        assert re.fullmatch(r"\d+\.\d+\.\d+", step["env"]["BUTLER_VERSION"])
        assert re.fullmatch(r"[0-9a-f]{64}", step["env"]["BUTLER_SHA256"])
        assert "BUTLER_SHA256" in step["run"]
    for name in ("APPIMAGETOOL", "RUNTIME"):
        assert re.search(rf'^{name}_SHA256="[0-9a-f]{{64}}"$', appimage,
                         re.MULTILINE)
    assert '--runtime-file "${RUNTIME_FILE}"' in appimage


def test_partner_center_workflow_uses_store_environment_and_env_tag():
    workflow = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "partner-center-submit.yml").read_text(
            encoding="utf-8",
        )
    )
    submit_job = workflow["jobs"]["submit"]
    env_spec = submit_job.get("environment")
    env_name = (
        env_spec.get("name") if isinstance(env_spec, dict) else env_spec
    )
    assert env_name == "store"
    assert "refs/heads/main" in str(submit_job.get("if", ""))

    job_env = submit_job.get("env") or {}
    assert job_env.get("TAG") == "${{ inputs.tag }}"
    assert job_env.get("MODE") == "${{ inputs.mode }}"

    input_interpolation = re.compile(r"\$\{\{\s*(?:github\.event\.)?inputs\.")
    assert input_interpolation.search("${{ inputs.tag }}")
    assert input_interpolation.search("${{ github.event.inputs.tag }}")

    for step in submit_job["steps"]:
        run_script = step.get("run")
        if run_script:
            assert not input_interpolation.search(run_script), (
                f"Step {step.get('name')!r} interpolates workflow inputs directly "
                "into bash instead of passing them through env:"
            )


def test_partner_center_takes_an_msix_only_from_a_published_release():
    """A run whose GitHub Release step failed must not feed the Store.

    The Windows job uploads ``stemma-msix`` before it publishes the release,
    so a completed run can hold an MSIX for a tag that was never released.
    """
    workflow = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "partner-center-submit.yml").read_text(
            encoding="utf-8",
        )
    )
    steps = workflow["jobs"]["submit"]["steps"]
    script = next(
        step["run"] for step in steps if "stemma-msix" in step.get("run", "")
    )
    release_check = script.index('gh release view "$TAG"')
    assert release_check < script.index("gh run download")
    assert release_check < script.index("curl ")


def test_youtube_ejs_and_workflows_wired():
    assert "yt-dlp-ejs" in _floating_requirements()
    _locked_version("yt-dlp-ejs")

    ci_workflow = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    yt_job = ci_workflow["jobs"].get("youtube-smoke-test")
    assert yt_job is not None
    assert "schedule" in str(yt_job.get("if", ""))
    assert "workflow_dispatch" in str(yt_job.get("if", ""))
    yt_commands = "\n".join(str(s.get("run", "")) for s in yt_job["steps"])
    assert "pip install --require-hashes -r requirements-release.txt" in yt_commands
    assert "scripts/fetch_js_runtime.py" in yt_commands
    assert "scripts/smoke_youtube_download.py" in yt_commands
    # The lock-age check and the canary warn without failing the job, and
    # run even after the locked smoke test fails (#260).
    warn_steps = {
        name: step for step in yt_job["steps"]
        if (name := step.get("name", "")) in (
            "Check yt-dlp lock age", "Canary smoke test on the newest yt-dlp",
        )
    }
    assert len(warn_steps) == 2
    for step in warn_steps.values():
        assert step.get("continue-on-error") is True
        assert "!cancelled()" in str(step.get("if", ""))
    assert yt_job["steps"][-1]["name"] == (
        "Canary smoke test on the newest yt-dlp"
    )
    assert yt_job.get("permissions", {}).get("issues") == "write"

    release_workflow = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    )
    build_steps = release_workflow["jobs"]["build"]["steps"]
    step_names = [s.get("name", "") for s in build_steps]
    fetch_idx = next(
        i for i, s in enumerate(build_steps)
        if "scripts/fetch_js_runtime.py" in str(s.get("run", ""))
    )
    pyinstaller_idx = step_names.index("Build executable")
    assert fetch_idx < pyinstaller_idx

    diag_step = next(
        s for s in build_steps if s.get("name") == "Validate frozen diagnostics"
    )
    assert "YouTube JS runtime:" in diag_step["run"]


def test_linux_build_bundles_and_checks_the_terminal_ui():
    """The AppImage ships --tui; the Windows build must not (no terminal)."""
    workflow = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["build-linux"]["steps"]
    install = next(s for s in steps if s.get("name") == "Install dependencies")
    assert "-r requirements-release-linux.txt" in install["run"]
    assert "-r requirements-tui.txt" in (
        _ROOT / "requirements-release-linux.in"
    ).read_text(encoding="utf-8")
    assert "textual" in _lock_pins("requirements-release-linux.txt")
    assert "textual" not in _lock_pins("requirements-release.txt")
    diag = next(
        s for s in steps if s.get("name") == "Validate frozen diagnostics"
    )
    assert "Terminal UI: textual" in diag["run"]
    windows = workflow["jobs"]["build"]["steps"]
    assert not any(
        "requirements-tui.txt" in str(s.get("run", "")) for s in windows
    )
    spec = (_ROOT / "stemma.spec").read_text(encoding="utf-8")
    assert 'collect_all("textual")' in spec
    assert '["textual", "rich"] if sys.platform == "win32"' in spec
    dev = (_ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "-r requirements-tui.txt" in dev


def test_locked_yt_dlp_ejs_is_the_one_yt_dlp_expects():
    """yt-dlp hash-checks the solver scripts; another version is skipped.

    pip-compile cannot see yt-dlp's ``default`` extra pin, so the lock could
    pick a newer yt-dlp-ejs than yt-dlp accepts (#260). Checked when the
    installed yt-dlp is the locked one, as in CI.
    """
    try:
        installed = metadata.version("yt-dlp")
    except metadata.PackageNotFoundError:
        pytest.skip("yt-dlp is not installed")
    if Version(installed) != _locked_version("yt-dlp"):
        pytest.skip(f"installed yt-dlp {installed} is not the locked one")

    expected = SpecifierSet(lock_age_script.expected_ejs_specifier())
    locked = _locked_version("yt-dlp-ejs")
    assert locked in expected, (
        f"yt-dlp {installed} expects yt-dlp-ejs{expected}, but the lock has "
        f"{locked}. Pin it with --upgrade-package (docs/DEVELOPMENT.md)."
    )


def test_ytdlp_lock_refresh_workflow_is_wired():
    """The lock-refresh workflow compiles where the lock is made (#260)."""
    workflow = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "refresh-ytdlp-lock.yml")
        .read_text(encoding="utf-8")
    )
    # PyYAML reads the bare "on" key as True.
    assert set(workflow[True]) == {"workflow_dispatch"}
    job = workflow["jobs"]["refresh"]
    assert job["runs-on"] == "windows-latest"
    assert job["if"] == "github.ref == 'refs/heads/main'"
    assert job["permissions"] == {
        "contents": "write", "pull-requests": "write", "actions": "write",
    }
    setup = next(step for step in job["steps"]
                 if str(step.get("uses", "")).startswith("actions/setup-python"))
    assert setup["with"]["python-version"] == "3.12"
    runs = "\n".join(str(step.get("run", "")) for step in job["steps"])
    assert "scripts/refresh_ytdlp_lock.py" in runs
    assert "pip install --require-hashes -r requirements-release.txt" in runs
    assert "gh workflow run ci.yml" not in runs
    # pwsh steps exit with $LASTEXITCODE, so a refused gh pr create would
    # fail the job and skip refresh-linux unless the step exits 0 itself.
    push = next(step for step in job["steps"] if step.get("id") == "push")
    assert push["run"].rstrip().endswith("exit 0")
    assert job["outputs"]["branch"] == "${{ steps.push.outputs.branch }}"

    # The Linux lock is compiled on Linux, on the same branch, before CI.
    linux = workflow["jobs"]["refresh-linux"]
    assert linux["needs"] == "refresh"
    assert linux["runs-on"].startswith("ubuntu-")
    linux_runs = "\n".join(str(step.get("run", "")) for step in linux["steps"])
    assert "scripts/refresh_ytdlp_lock.py --lock linux" in linux_runs
    assert ("pip install --require-hashes -r requirements-release-linux.txt"
            in linux_runs)
    assert "pytest tests/test_dependency_locks.py" in linux_runs
    assert "--deselect" not in linux_runs
    assert "gh workflow run ci.yml" in linux_runs
    # Inputs reach the scripts through env:, never interpolated into them.
    assert not re.search(r"\$\{\{\s*(?:github\.event\.)?inputs\.", runs)
