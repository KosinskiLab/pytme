"""
Run the guide's Python examples and check its shell commands.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import importlib
import re
import shlex
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "guide"
SHELL_PAGES = [*sorted(GUIDE.glob("*.rst")), *sorted((ROOT / "docs").glob("*.rst"))]
FENCE = re.compile(r"^(\s*)```bash\s*$")


def _indent(line):
    return len(line) - len(line.lstrip())


def code_blocks(path, language="python"):
    """Yield the source of every block not preceded by ``.. skip-test``."""
    directive = re.compile(rf"^(\s*)\.\. code-block:: {language}\s*$")
    lines = path.read_text().splitlines()
    previous = ""
    i = 0
    while i < len(lines):
        match = directive.match(lines[i])
        if match is None:
            if lines[i].strip():
                previous = lines[i].strip()
            i += 1
            continue

        depth, start = len(match.group(1)), i + 1
        while start < len(lines) and lines[start].strip().startswith(":"):
            start += 1
        end = start
        while end < len(lines) and (
            not lines[end].strip() or _indent(lines[end]) > depth
        ):
            end += 1

        if previous != ".. skip-test":
            # Padding keeps traceback line numbers equal to the rst's.
            source = "\n" * start + textwrap.dedent("\n".join(lines[start:end]))
            yield source
        previous, i = "", end


@pytest.mark.parametrize("page", sorted(GUIDE.glob("*.rst")), ids=lambda p: p.name)
def test_guide_examples_run(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__docs__"}
    for source in code_blocks(page):
        exec(compile(source, str(page), "exec"), namespace)


def fenced_blocks(path):
    """Yield the source of every ``bash`` fence of a Markdown file."""
    lines = path.read_text().splitlines()
    i = 0
    while i < len(lines):
        if FENCE.match(lines[i]) is None:
            i += 1
            continue
        start = i + 1
        end = start
        while end < len(lines) and not lines[end].strip().startswith("```"):
            end += 1
        yield "\n" * start + textwrap.dedent("\n".join(lines[start:end]))
        i = end + 1


def pytme_commands(source):
    """Yield ``(line, argv)`` of every ``pytme`` command of a shell snippet."""
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        first, text = i, lines[i].strip().removeprefix("$ ")
        i += 1
        if not text.startswith("pytme "):
            continue
        while i < len(lines):
            if text.endswith("\\"):
                text = text[:-1] + " " + lines[i].strip()
            else:
                try:
                    shlex.split(text, comments=True)
                    break
                except ValueError:
                    text += "\n" + lines[i].strip()
            i += 1
        yield first + 1, shlex.split(text, comments=True)


def shell_commands():
    for page in [*SHELL_PAGES, ROOT / "README.md"]:
        if page.suffix == ".rst":
            sources = code_blocks(page, "bash")
        else:
            sources = fenced_blocks(page)
        for source in sources:
            for line, argv in pytme_commands(source):
                yield pytest.param(argv, id=f"{page.name}:{line}")


def parse_command(argv):
    """Parse ``argv`` (starting with ``pytme``) with the parser of its tool."""
    from tme.cli import batch, main, utils

    name, *rest = argv[1:]
    if name.startswith("-"):
        main.main(argv[1:])
        return

    if name == "utils":
        name, *rest = rest
        module = importlib.import_module(utils._UTILS_SUBCOMMANDS[name]["module"])
    else:
        module = importlib.import_module(main._SUBCOMMANDS[name]["module"])

    if name == "batch":
        args = batch.parse_args(rest)
        tool = batch.TOOLS[args.command]
        sides = {
            slot.option: [Path("side")]
            for slot in tool.sides
            if getattr(args, slot.dest)
        }
        dataset = batch.Dataset("dataset", [Path("anchor")], sides)
        task = batch.Task(tool, dataset, args.child, args.output_dir)
        batch._prepare([task], args.command, args.child)
    elif hasattr(module, "parse_args"):
        module.parse_args(rest)
    else:
        module.get_parser().parse_args(rest)


def check_command(argv, capsys):
    try:
        parse_command(argv)
        return
    except SystemExit as error:
        if error.code in (0, None):
            return
        message = capsys.readouterr().err.strip() or str(error.code)
    except KeyError as error:
        message = f"unknown command {error}"
    pytest.fail(f"{shlex.join(argv)}\n{message}", pytrace=False)


@pytest.mark.parametrize("argv", tuple(shell_commands()))
def test_shell_commands_parse(argv, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr("tme.cli._common.existing_file", lambda path: path)
    check_command(argv, capsys)
