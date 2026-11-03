"""Style rules that pylint and the formatters do not check."""

import ast
import re
import tokenize
from pathlib import Path

from tests.repo.test_structure import REPO, repo_files

ESCAPES = ("noqa", "pylint: disable", "type: ignore", "isort: skip", "fmt: off")
COMMENTED = (".py", ".sh", ".yaml", ".yml", ".toml")
MAX_COMMENT_RUN = 2


def python_files() -> list[Path]:
    """Return every Python file git would commit."""
    return [REPO / f for f in repo_files() if f.endswith(".py")]


def library_modules() -> list[Path]:
    """Return the package's library modules, which must not print."""
    return [p for p in python_files() if p.parent == REPO / "src/v2d_t3"]


def docstrings(path: Path) -> list[tuple[int, str]]:
    """Return (line, text) of every module, class and function docstring in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [tree, *ast.walk(tree)]
    found = []
    for node in nodes:
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef):
            text = ast.get_docstring(node, clean=False)
            if text is not None:
                found.append((getattr(node, "lineno", 1), text))
    return found


def comment_runs(path: Path) -> list[int]:
    """Return the first line of every run of more than two consecutive comment lines."""
    lines = path.read_text(encoding="utf-8").splitlines()
    runs, start, length = [], 0, 0
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("#") and not stripped.startswith("#!"):
            start, length = (start, length + 1) if length else (number, 1)
            if length == MAX_COMMENT_RUN + 1:
                runs.append(start)
        else:
            length = 0
    return runs


def test_docstring_summaries_end_with_a_period():
    """Every docstring's first line is a sentence ending with a period."""
    bad = [
        f"{p.relative_to(REPO)}:{line}"
        for p in python_files()
        for line, text in docstrings(p)
        if not text.strip().splitlines()[0].rstrip().endswith(".")
    ]
    assert not bad, f"docstring summary without a final period: {bad}"


def test_docstrings_are_one_line_or_a_summary_and_a_block():
    """A multi-line docstring has a one-line summary, then a blank line."""
    bad = []
    for path in python_files():
        for line, text in docstrings(path):
            body = text.strip().splitlines()
            if len(body) > 1 and body[1].strip():
                bad.append(f"{path.relative_to(REPO)}:{line}")
    assert not bad, f"docstring summary runs over one line: {bad}"


def test_no_linter_escapes():
    """No file silences a linter; the code is fixed instead."""
    found = []
    for path in python_files():
        with path.open("rb") as handle:
            for token in tokenize.tokenize(handle.readline):
                if token.type == tokenize.COMMENT and any(e in token.string for e in ESCAPES):
                    found.append(f"{path.relative_to(REPO)}:{token.start[0]}")
    assert not found, f"linter escapes: {found}"


def test_no_comment_runs_longer_than_two_lines():
    """No comment runs over two lines; longer explanations belong in docs."""
    files = [REPO / f for f in repo_files() if f.endswith(COMMENTED) or Path(f).name == "Makefile"]
    runs = [f"{p.relative_to(REPO)}:{line}" for p in files for line in comment_runs(p)]
    assert not runs, f"comment runs over {MAX_COMMENT_RUN} lines: {runs}"


def test_library_modules_do_not_print():
    """Library modules log or return; only commands print their verdict."""
    bad = [
        str(p.relative_to(REPO))
        for p in library_modules()
        if re.search(r"^\s*print\(", p.read_text(encoding="utf-8"), re.M)
    ]
    assert not bad, f"print in library modules: {bad}"


def test_elapsed_time_uses_the_monotonic_clock():
    """Durations come from time.monotonic, which does not jump with clock changes."""
    bad = [
        str(p.relative_to(REPO))
        for p in python_files()
        if any(
            isinstance(node, ast.Attribute)
            and node.attr == "time"
            and isinstance(node.value, ast.Name)
            and node.value.id == "time"
            for node in ast.walk(ast.parse(p.read_text(encoding="utf-8")))
        )
    ]
    assert not bad, f"time.time() used: {bad}"
