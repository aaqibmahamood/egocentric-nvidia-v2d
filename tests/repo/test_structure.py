"""Repository structure and hygiene gate.

Walks the files git would commit (tracked plus untracked, not ignored) and fails on: Python in
scripts/, a script nothing references, drawer directories, sys.path edits outside the register,
console scripts out of step with src/v2d_t3/cli/, tests that mirror no module, and host-specific
or private text. Private terms come from the file named by V2D_PRIVATE_TERMS when set, so the
list itself never enters the repo.
"""

import os
import re
import subprocess
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PRIVATE_TERMS = Path(os.environ.get("V2D_PRIVATE_TERMS", "/nonexistent"))
# Text that names a particular machine or person rather than a technical requirement.
HOST_PATTERNS = [r"/home/", r"/mnt/", r"\bworkstation\b", r"\blaptop\b", r"\brented\b"]
# sys.path edits that are deliberate, each with its reason; empty while none is needed.
SYS_PATH_REGISTER: dict[str, str] = {}
DRAWERS = {"utils", "helpers", "common", "misc"}
SCAN_SKIP = {"LICENSE", "tests/repo/test_structure.py"}


def repo_files() -> list[str]:
    """Return the files git would commit, outside external/."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(f for f in out.split() if not f.startswith("external/") and (REPO / f).exists())


def test_scripts_hold_shell_only():
    """scripts/ holds shell only; Python lives in the package."""
    bad = [f for f in repo_files() if f.startswith("scripts/") and not f.endswith(".sh")]
    assert not bad, f"scripts/ holds shell only; move Python into src/v2d_t3/cli/: {bad}"


def test_every_script_has_a_consumer():
    """Every script is referenced by the Makefile, CI, the README or another script."""
    files = repo_files()
    consumers = [
        f
        for f in files
        if f in ("Makefile", "README.md") or f.startswith((".github/workflows/", "scripts/"))
    ]
    texts = {f: (REPO / f).read_text(encoding="utf-8") for f in consumers}
    orphans = [
        s
        for s in files
        if s.startswith("scripts/")
        and not any(Path(s).name in text for name, text in texts.items() if name != s)
    ]
    assert not orphans, f"no Makefile, CI, README or script references: {orphans}"


def test_no_drawer_directories():
    """No directory is named for no role (utils, helpers, common, misc)."""
    bad = sorted({part for f in repo_files() for part in Path(f).parts[:-1] if part in DRAWERS})
    assert not bad, f"name directories for their role: {bad}"


def test_sys_path_edits_are_registered():
    """sys.path edits appear only where registered, with the reason."""
    hits = [
        f
        for f in repo_files()
        if f.endswith(".py")
        and f != "tests/repo/test_structure.py"
        and re.search(r"sys\.path\.(insert|append)", (REPO / f).read_text(encoding="utf-8"))
    ]
    assert sorted(hits) == sorted(
        SYS_PATH_REGISTER
    ), f"sys.path edits {hits}; register {sorted(SYS_PATH_REGISTER)} (stale entries fail too)"


def test_console_scripts_match_cli_modules():
    """Every command module is a declared console script and back."""
    scripts = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "scripts"
    ]
    declared = {target.split(":")[0].rsplit(".", 1)[1] for target in scripts.values()}
    modules = {
        Path(f).stem
        for f in repo_files()
        if f.startswith("src/v2d_t3/cli/")
        and re.search(r"^def main\(", (REPO / f).read_text(encoding="utf-8"), re.M)
    }
    assert declared == modules, f"declared {sorted(declared)} vs modules {sorted(modules)}"
    for name, target in scripts.items():
        assert name == "v2d-" + target.split(":")[0].rsplit(".", 1)[1].replace("_", "-"), name


def test_tests_mirror_src():
    """Each test sits at its module's path: tests/<area>/test_<m>.py mirrors src/v2d_t3/<area>."""
    files = set(repo_files())
    tests = [f for f in files if re.fullmatch(r"tests/(\w+/)?test_\w+\.py", f)]
    orphans = []
    for f in tests:
        area = Path(f).parent.relative_to("tests")
        if area.parts[:1] == ("repo",):
            continue
        module = Path("src/v2d_t3") / area / (Path(f).stem.removeprefix("test_") + ".py")
        if module.as_posix() not in files:
            orphans.append(f)
    assert not orphans, f"tests not at their module's path: {orphans}"


def test_no_host_specific_or_private_text():
    """No file names a machine, a person or a private term."""
    patterns = list(HOST_PATTERNS)
    if PRIVATE_TERMS.exists():
        patterns += [
            rf"\b{re.escape(t.strip())}\b"
            for t in PRIVATE_TERMS.read_text(encoding="utf-8").splitlines()
            if t.strip() and not t.startswith("#")
        ]
    found = []
    for f in repo_files():
        if f in SCAN_SKIP:
            continue
        try:
            text = (REPO / f).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        found += [f"{f}: {p}" for p in patterns if re.search(p, text, re.IGNORECASE)]
    assert not found, "host-specific or private text:\n" + "\n".join(found)
