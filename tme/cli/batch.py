"""
``pytme batch`` execution of jobs.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import fnmatch
import importlib
import logging
import re
import shlex
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp

from . import _common

logger = logging.getLogger("tme.batch")

__all__ = ["get_parser", "main"]


def _glob_regex(name: str) -> re.Pattern:
    """Translate glob ``name`` to a regex whose one group captures the ``*``."""
    return re.compile(fnmatch.translate(name).replace(".*", "(.*)", 1))


class _Checker(argparse.ArgumentParser):
    """Parser that raises ValueError instead of exiting."""

    def error(self, message: str):
        raise ValueError(message)


def child_parser(kind: str) -> argparse.ArgumentParser:
    """Parser of ``pytme {kind}`` that raises ValueError instead of exiting."""
    module = importlib.import_module(f"tme.cli.{kind}")
    return _Checker(
        prog=f"pytme {kind}",
        parents=[module.get_parser()],
        formatter_class=_common.HelpFormatter,
        add_help=False,
    )


def slot_aliases(
    child: argparse.ArgumentParser, options: set[str]
) -> dict[str, tuple[str, ...]]:
    """Every spelling of ``options`` in the ``child`` parser."""
    aliases = {}
    for option in sorted(options):
        action = child._option_string_actions.get(option)
        if action is None:
            raise SystemExit(
                f"pytme batch: {child.prog} no longer accepts {option}. The tool's "
                "slots in tme/cli/batch.py need updating."
            )
        aliases[option] = tuple(action.option_strings)
    return aliases


def find_slot_conflicts(
    child: argparse.ArgumentParser, options: set[str], tail: list[str]
) -> list[str]:
    """Which of ``options`` also appear in ``tail``."""
    if not options:
        return []

    scanner = argparse.ArgumentParser(add_help=False)
    dests = {}
    for option, spellings in slot_aliases(child, options).items():
        dest = option.lstrip("-").replace("-", "_")
        dests[dest] = option
        scanner.add_argument(*spellings, dest=dest, nargs="?")

    namespace, _ = scanner.parse_known_args(tail)
    return sorted(dests[d] for d, v in vars(namespace).items() if v is not None)


@dataclass(frozen=True)
class Slot:
    """
    Batch pattern option and the child option its matched files are passed to.

    Parameters
    ----------
    option : str
        Batch option taking the glob pattern, such as ``--targets``.
    child : str
        Child option the matched files are passed to, such as ``--target``.
    help : str
        Help text of ``option``.
    single : bool, optional
        Takes one pattern and one file per dataset.
    aliases : tuple of str, optional
        Older spellings of ``option``.
    """

    option: str
    child: str
    help: str
    single: bool = False
    aliases: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return self.option.lstrip("-")

    @property
    def dest(self) -> str:
        return self.label.replace("-", "_")


@dataclass(frozen=True)
class Tool:
    """
    Dataset discovery and child arguments of one subcommand.

    Parameters
    ----------
    kind : str
        Subcommand name, such as ``match``.
    help : str
        Help text of the subcommand.
    anchor : Slot
        Pattern whose wildcard captures the key the side patterns pair on.
    sides : tuple of Slot
        Patterns paired to the anchor by that key.
    output : tuple of str
        Child option receiving the output path, and the path's name, which may
        contain ``{id}``.
    output_dir : str
        Default directory for the outputs.
    example : str
        Shown when the tail is not separated by ``--``.
    """

    kind: str
    help: str
    anchor: Slot
    sides: tuple[Slot, ...]
    output: tuple[str, str]
    output_dir: str
    example: str

    @property
    def slots(self) -> tuple[Slot, ...]:
        return (self.anchor, *self.sides)


@dataclass
class Dataset:
    """Files of one job, anchor files in ``inputs`` and side files by slot option."""

    dataset_id: str
    inputs: list[Path]
    sides: dict[str, list[Path]]


@dataclass
class Task:
    """
    One child invocation, the user's arguments plus the slots batch fills.

    Parameters
    ----------
    tool : Tool
        Subcommand the task runs.
    dataset : Dataset
        Files of this job.
    child_args : list of str
        What the user wrote after ``--``, forwarded untouched.
    output_dir : Path
        Directory the outputs are written to.
    """

    tool: Tool
    dataset: Dataset
    child_args: list[str]
    output_dir: Path

    @property
    def dataset_id(self) -> str:
        return self.dataset.dataset_id

    @property
    def executable(self) -> str:
        return f"pytme {self.tool.kind}"

    @property
    def launcher(self) -> tuple[str, ...]:
        """The command the job script runs, the interpreter that ran batch."""
        return (Path(sys.executable).as_posix(), "-m", "tme.cli.main", self.tool.kind)

    @property
    def output(self) -> Path:
        """Path passed to the child's output option."""
        _, name = self.tool.output
        return self.output_dir / name.format(id=self.dataset_id)

    def slots(self) -> dict[str, list[str]]:
        option, _ = self.tool.output
        slots = {
            self.tool.anchor.child: [str(p) for p in self.dataset.inputs],
            option: [str(self.output)],
        }
        for slot in self.tool.sides:
            files = self.dataset.sides.get(slot.option)
            if files:
                slots[slot.child] = [str(p) for p in files]
        return slots

    def argv(self) -> list[str]:
        """Child command line, user arguments first so batch's values win."""
        argv = list(self.child_args)
        for option, values in self.slots().items():
            argv.append(option)
            argv.extend(values)
        return argv

    def validate(self, child: argparse.ArgumentParser) -> None:
        """Run the tool's own argument checks on :meth:`argv`, exiting if invalid."""
        module = importlib.import_module(f"tme.cli.{self.tool.kind}")
        try:
            module.parse_args(self.argv(), parser=child)
        except ValueError as error:
            raise SystemExit(
                f"The command line assembled for {self.dataset_id} is not "
                f"valid for {self.executable}: {error}"
            )


@dataclass
class TaskGroup(Task):
    """
    One job running several tasks in a single process.

    Parameters
    ----------
    listing : Path
        File of pytme command lines, one task per line.
    """

    listing: Path = field(kw_only=True)

    @property
    def launcher(self) -> tuple[str, ...]:
        return (Path(sys.executable).as_posix(), "-m", "tme.cli._group")

    def argv(self) -> list[str]:
        return [str(self.listing)]


_PAIRING = "paired with the other patterns by the part matched by *"
_TARGETS = Slot(
    "--targets",
    "--target",
    single=True,
    aliases=("--tomograms",),
    help="Glob pattern for targets. The part matched by * is the key all other "
    "patterns pair on, e.g. the tilt series name in '/data/tomograms/rec_*_bin4.mrc'.",
)
_TILT_FILES = Slot(
    "--tilt-files",
    "--tilt-file",
    aliases=("--metadata",),
    help="Glob patterns for tilt metadata, one per kind of file, e.g. "
    "'/data/tilts/*.tlt' '/data/ctf/*_CTF.txt'. Every file matching a target's key is "
    "passed to its --tilt-file.",
)
_TARGET_MASKS = Slot(
    "--target-masks",
    "--target-mask",
    single=True,
    help=f"Glob pattern for target masks, {_PAIRING}, e.g. '/data/masks/*_mask.mrc'.",
)
_CONSTRAINTS = Slot(
    "--constraints",
    "--constraints",
    single=True,
    help=f"Glob pattern for STAR files of seed poses or surface meshes, {_PAIRING}, "
    "e.g. '/data/seeds/*.star'.",
)
_POSES = Slot(
    "--poses",
    "--poses",
    single=True,
    help=f"Glob pattern for STAR files of starting poses, {_PAIRING}, e.g. "
    "'/data/picks/*.star'.",
)
_SEARCH_MASKS = Slot(
    "--search-masks",
    "--search-mask",
    single=True,
    help=f"Glob pattern for search masks, {_PAIRING}, e.g. '/data/masks/*_mask.mrc'.",
)
_INPUT_FILES = Slot(
    "--input-files",
    "--input",
    help="Glob patterns for pytme match results, e.g. '/data/results/*.hdf5'. The "
    "part matched by * pairs them with the masks.",
)
_BACKGROUND_FILES = Slot(
    "--background-files",
    "--background-file",
    help=f"Glob patterns for pytme match results to normalize by, {_PAIRING}.",
)

TOOLS: dict[str, Tool] = {
    "match": Tool(
        kind="match",
        help="Run template matching.",
        anchor=_TARGETS,
        sides=(_TILT_FILES, _TARGET_MASKS, _SEARCH_MASKS, _CONSTRAINTS),
        output=("--output", "{id}.hdf5"),
        output_dir="./match",
        example="--targets '...' -- -i template.mrc -a 7",
    ),
    "pick": Tool(
        kind="pick",
        help="Extract picks from template matching results.",
        anchor=_INPUT_FILES,
        sides=(_BACKGROUND_FILES, _SEARCH_MASKS),
        output=("--output", "{id}.star"),
        output_dir="./pick",
        example="--input-files '...' -- --n-false-positives 1",
    ),
    "refine": Tool(
        kind="refine",
        help="Refine poses against their targets.",
        anchor=_TARGETS,
        sides=(_TILT_FILES, _TARGET_MASKS, _POSES),
        output=("--output", "{id}_refined.star"),
        output_dir="./refine",
        example="--targets '...' --poses '...' -- -i template.mrc --search-radius 30",
    ),
}


def glob_pattern(pattern: str) -> list[Path]:
    """Sorted files matching ``pattern``, which may hold at most one ``*``."""
    path = Path(pattern).absolute()
    if pattern.count("*") > 1:
        raise SystemExit(
            f"pytme batch: pattern '{pattern}' must contain exactly one '*'; "
            f"found {pattern.count('*')}. The '*' captures the dataset key. "
            "Use '?' for other single-character matches, e.g. 'tomo/rec_*_bin?.mrc'. "
            "Wildcards are supported only in filenames, not directories."
        )
    return sorted(Path(path.parent).glob(path.name))


def has_wildcard(pattern: str) -> bool:
    """Whether the file name of ``pattern`` holds a ``*``."""
    return "*" in Path(pattern).name


def captured_keys(pattern: str) -> list[tuple[str, str, Path]]:
    """Identifier, join key and path of every file matching ``pattern``."""
    matcher = _glob_regex(Path(pattern).name) if has_wildcard(pattern) else None
    ret = []
    for file in glob_pattern(pattern):
        dataset_id = _common.file_stem(file.name)
        if matcher is None:
            ret.append((dataset_id, dataset_id, file))
            continue
        match = matcher.match(file.name)
        if match is None:
            # glob matched but the key regex did not, so the two disagree.
            raise SystemExit(
                f"pytme batch: could not extract a dataset key from '{file.name}' "
                f"despite matching pattern '{pattern}'. Nothing submitted. "
                "Please report this as a bug."
            )
        ret.append((dataset_id, match.group(1), file))
    return ret


def _sample(values: list[str], limit: int = 8) -> str:
    """Join at most ``limit`` of ``values``, counting the rest."""
    if len(values) <= limit:
        return ", ".join(values)
    return f"{', '.join(values[:limit])} and {len(values) - limit} more"


def _report_unpaired(
    pattern: str,
    anchor: str,
    unpaired: dict[str, list[Path]],
    dataset_keys: dict[str, str],
    paired_any: bool,
):
    """Warn about unpaired files, naming the keys on both sides."""
    if not unpaired:
        return None
    skipped = sorted(p.name for paths in unpaired.values() for p in paths)
    names, theirs = _sample(skipped), _sample(sorted(unpaired))
    ours = _sample(sorted(set(dataset_keys.values())))
    count = "1 file" if len(skipped) == 1 else f"{len(skipped)} files"
    if paired_any:
        logger.warning(
            f"Skipping {count} matching '{pattern}' with no dataset, {names}. "
            f"Its * captured {theirs}, but {anchor} captured {ours}."
        )
        return None
    logger.warning(
        f"No file matching '{pattern}' pairs with a dataset. Its * captured "
        f"{theirs}, but {anchor} captured {ours}. The two must match."
    )
    return None


def group_by_key(
    pattern: str, dataset_keys: dict[str, str], anchor: str
) -> dict[str, list[Path]]:
    """
    Files matching ``pattern``, grouped by the dataset with the same key.

    A pattern without ``*`` must match one file, which every dataset receives.
    ``anchor`` is quoted in the warning about unpaired files.
    """
    if not dataset_keys:
        return {}

    by_key = {}
    for _, key, file in captured_keys(pattern):
        by_key.setdefault(key, []).append(file)
    if not by_key:
        logger.warning(f"No file matches '{pattern}'.")
        return {}

    if not has_wildcard(pattern):
        files = [file for paths in by_key.values() for file in paths]
        if len(files) > 1:
            shared = _sample(sorted(file.name for file in files))
            raise SystemExit(
                f"pytme batch: the pattern '{pattern}' has no *, which means "
                f"one file shared by every dataset, but it matches "
                f"{len(files)} files, {shared}. Add a * so that each file "
                "pairs with the dataset whose key it carries."
            )
        return {dataset_id: list(files) for dataset_id in dataset_keys}

    ret, unpaired = {}, {}
    for key, paths in by_key.items():
        owners = [i for i, theirs in dataset_keys.items() if theirs == key]
        if not owners:
            unpaired[key] = paths
            continue
        for dataset_id in owners:
            ret.setdefault(dataset_id, []).extend(paths)

    _report_unpaired(pattern, anchor, unpaired, dataset_keys, bool(ret))
    return ret


def _select(
    inputs: dict[str, list[Path]],
    keys: dict[str, str],
    only: list[str] | None,
) -> dict[str, list[Path]]:
    """
    Datasets whose key is in ``only``, warning about entries that match none.

    Keys are the ``*`` captures of the anchor pattern, not dataset identifiers.
    """
    if only is None:
        return inputs

    wanted = set(only)
    kept = {k: v for k, v in inputs.items() if keys.get(k) in wanted}
    missing = [name for name in only if name not in {keys.get(k) for k in kept}]
    if missing:
        logger.warning(
            f"{len(missing)} --datasets entries match no dataset and are "
            f"ignored, {', '.join(missing)}."
        )
    return kept


def _first(files: list[Path], dataset_id: str, pattern: str) -> list[Path]:
    """First file of a slot, warning when several share a key."""
    if len(files) > 1:
        logger.warning(
            f"{len(files)} files matching '{pattern}' pair with {dataset_id}. "
            f"Using {files[0].name}. Narrow the pattern to one per dataset."
        )
    return files[:1]


def discover(
    tool: Tool,
    patterns: dict[str, list[str]],
    only: list[str] | None = None,
) -> list[Dataset]:
    """
    Datasets matching ``patterns``, one per anchor identifier.

    ``patterns`` is keyed by batch option, and ``only`` lists the keys to keep.

    Raises
    ------
    ValueError
        If a selected dataset lacks a file for any supplied side pattern.
    """
    by_key = {}
    for index, pattern in enumerate(patterns[tool.anchor.option]):
        for name, key, file in captured_keys(pattern):
            by_key.setdefault(key, []).append((index, name, file))

    # One file per pattern under a key is one dataset, as with --tilt-files, named
    # after its first file like every other dataset. Several from one pattern, such
    # as two binnings, stay datasets of their own.
    keys, inputs = {}, {}
    for key, members in by_key.items():
        indices = [index for index, _, _ in members]
        one_dataset = len(set(indices)) == len(indices)
        if one_dataset:
            groups = [(members[0][1], [file for _, _, file in members])]
        else:
            groups = [(name, [file]) for _, name, file in members]

        for name, files in groups:
            if name in keys and keys[name] != key:
                action = (
                    "Using the later inputs."
                    if one_dataset
                    else "Combining inputs under the earlier key."
                )
                logger.warning(
                    f"Batch dataset name collision for '{name}'. "
                    f"Key '{keys[name]}' has {', '.join(map(str, inputs[name]))} "
                    f"and key '{key}' has {', '.join(map(str, files))}. {action}"
                )
            if one_dataset:
                keys[name], inputs[name] = key, files
            else:
                keys.setdefault(name, key)
                inputs.setdefault(name, []).extend(files)
    anchor = ", ".join(f"'{p}'" for p in patterns[tool.anchor.option])
    selected = _select(inputs, keys, only)

    # Pair against all datasets so files of deselected datasets are not reported.
    missing, sides = [], {slot.option: {} for slot in tool.sides}
    for slot in tool.sides:
        for pattern in patterns.get(slot.option) or ():
            paired = group_by_key(pattern, keys, anchor)
            for dataset_id in selected:
                if not paired.get(dataset_id):
                    missing.append(
                        f"  - {dataset_id}: missing {slot.label} matching '{pattern}'"
                    )

            for dataset_id, files in paired.items():
                sides[slot.option].setdefault(dataset_id, []).extend(files)

    if missing:
        raise ValueError(
            "Files are missing for supplied patterns:\n" + "\n".join(missing)
        )

    datasets, report = [], {}
    for dataset_id, files in sorted(selected.items()):
        if tool.anchor.single:
            files = _first(files, dataset_id, anchor)

        found, line = {}, f"{tool.anchor.label} {len(files)}"
        for slot in tool.sides:
            given = patterns.get(slot.option)
            if not given:
                continue

            found[slot.option] = sides[slot.option].get(dataset_id, [])
            if slot.single:
                found[slot.option] = _first(found[slot.option], dataset_id, given[0])
            line += f" | {slot.label} Ok"

        report[dataset_id] = line
        datasets.append(
            Dataset(
                dataset_id=dataset_id,
                inputs=list(files),
                sides=found,
            )
        )

    _common.print_block("Datasets", report, logger)
    return datasets


def _scheduler_log_text(output: str) -> str:
    """Keep scheduler diagnostics readable in redirected logs."""
    if any(unicodedata.category(char) == "Cc" for char in output if char not in "\t\n"):
        return "Could not display scheduler output containing control characters."
    return output


class ExecutionBackend:
    """Generic script-based job executor."""

    def __init__(
        self,
        submit_command: str = "auto",
        submit_args: str = "",
        script_dir: Path | None = None,
        dry_run: bool = False,
        force: bool = True,
        environment_setup: str = "",
    ):
        if script_dir is None:
            # One directory per run, so concurrent users never share a script name.
            script_dir = Path(mkdtemp(prefix="pytme_batch_"))

        self.script_dir = script_dir
        self.script_dir.mkdir(exist_ok=True, parents=True)

        self.force = force
        self.dry_run = dry_run

        self.submit_args = submit_args
        self.submit_command = resolve_submit_command(submit_command)
        self.environment_setup = environment_setup

    def create_script(self, task: Task, path: Path, submit_command: str = ""):
        """Write the executable shell script for ``task`` to ``path``."""
        task.output_dir.mkdir(parents=True, exist_ok=True)

        # Paths with spaces and shell metacharacters remain one argument.
        command_parts, current = [shlex.join(task.launcher)], []
        for token in task.argv():
            if token.startswith("-") and current:
                command_parts.append(" ".join(current))
                current = []
            current.append(shlex.quote(token))
        command_parts.append(" ".join(current))

        script_lines = ["#!/bin/bash", ""]
        if self.environment_setup:
            script_lines.extend(["# Environment setup", self.environment_setup, ""])

        if submit_command:
            script_lines.extend(["# Submission command", f"# {submit_command}", ""])

        # Make relative paths work.
        script_lines.extend([f"cd {shlex.quote(Path.cwd().as_posix())}", ""])

        script_lines.append(" \\\n    ".join(command_parts))
        with open(path, "w", newline="\n") as f:
            f.write("\n".join(script_lines) + "\n")
        path.chmod(0o755)

    def submit_job(self, task: Task) -> tuple[str, str]:
        """
        Write and submit the script for ``task``, skipping existing results unless
        forced.

        Returns
        -------
        tuple of str and str
            ``"sent"``, ``"skipped"`` or ``"failed"``, and the submit command's
            output or the reason the script was not sent.
        """

        script_path = None
        try:
            # Dry runs skip existing results too, so their summary matches a real one.
            if task.output.exists() and not self.force:
                return "skipped", f"{task.output} exists and force was not set."

            script_path = self.script_dir / f"pytme_{task.dataset_id}.sh"

            logs = _log_files(task)
            cmd = shlex.split(self.submit_command)
            if self.submit_args:
                placeholders = {
                    "output_file": str(logs[0]),
                    "error_file": str(logs[1]),
                    "job_name": f"{task.executable.replace(' ', '_')}_{task.dataset_id}",
                }
                # Quoted, so paths with spaces stay one argument after splitting.
                quoted = {k: shlex.quote(v) for k, v in placeholders.items()}
                cmd.extend(shlex.split(self.submit_args.format(**quoted)))

            # bash on Windows reads forward slashes only.
            cmd.append(script_path.as_posix())

            self.create_script(task, path=script_path, submit_command=shlex.join(cmd))
            if self.dry_run:
                return "sent", f"DRY_RUN: {script_path}"

            # Windows would search System32 before PATH.
            cmd[0] = shutil.which(cmd[0]) or cmd[0]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                errors="replace",
                check=True,
            )
            message = _scheduler_log_text(result.stdout).strip() or "sent"
            logger.info(f"{task.dataset_id}: {message}")
            return "sent", message

        except subprocess.CalledProcessError as e:
            stderr = _scheduler_log_text(e.stderr or "")
            return "failed", f"{script_path} failed: {stderr}"
        except Exception as e:
            return (
                "failed",
                f"Submission error for {script_path or task.dataset_id}: {e}",
            )

    def submit_jobs(self, tasks: list) -> list[tuple[str, str]]:
        """Submit multiple jobs."""
        return [self.submit_job(task) for task in tasks]


def resolve_submit_command(submit_command: str) -> str:
    """``auto`` becomes the first scheduler on ``PATH``, or bash to run locally."""
    if submit_command != "auto":
        return submit_command
    return next((x for x in ("sbatch", "qsub", "bsub") if shutil.which(x)), "bash")


def _log_files(task: "Task") -> tuple[Path, Path]:
    directory, name = task.output_dir, task.dataset_id
    return directory / f"{name}.out", directory / f"{name}.err"


def _add_slot(group: argparse._ArgumentGroup, slot: Slot, required: bool):
    if slot.single:
        group.add_argument(
            slot.option,
            *slot.aliases,
            dest=slot.dest,
            required=required,
            action=_common.RenamedAction,
            help=slot.help,
        )
        return None
    group.add_argument(
        slot.option,
        *slot.aliases,
        dest=slot.dest,
        nargs="+",
        default=[],
        required=required,
        action=_common.AliasedAction,
        metavar="PATTERN",
        help=slot.help,
    )
    return None


def _add_tool_parser(
    subparsers: argparse._SubParsersAction, tool: Tool
) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        tool.kind,
        help=tool.help,
        prog=f"pytme batch {tool.kind}",
        formatter_class=_common.HelpFormatter,
        # Else a --submit-args value such as "--output=..." reads as --output-dir.
        allow_abbrev=False,
        epilog=f"Everything after -- is passed to `pytme {tool.kind}` verbatim.",
    )
    discovery = parser.add_argument_group("Dataset Discovery")
    for slot in tool.slots:
        _add_slot(discovery, slot, required=slot is tool.anchor)
    discovery.add_argument(
        "--datasets",
        "--tomo-list",
        dest="datasets",
        type=_common.existing_file,
        action=_common.RenamedAction,
        help="File listing the datasets to process, one key per line, e.g. 'TS_037' "
        "for '/data/tomograms/rec_*_bin4.mrc'.",
    )

    job = parser.add_argument_group("Job Submission")
    job.add_argument(
        "--output-dir",
        type=Path,
        default=tool.output_dir,
        help="Directory for the results.",
    )
    job.add_argument(
        "--script-dir", type=Path, help="Directory for the generated scripts."
    )
    job.add_argument(
        "--environment-setup",
        help="Commands that set up the environment each job runs in, e.g. loading a "
        "module. Jobs otherwise run in the environment that ran batch.",
    )
    job.add_argument(
        "--submit-command",
        default="auto",
        help="Command that submits each script, e.g. sbatch, qsub or bsub, or bash to "
        "run locally. 'auto' takes the first of sbatch, qsub and bsub found, else "
        "bash.",
    )
    job.add_argument(
        "--submit-args",
        help="Arguments for the submit command, such as the partition and resources, "
        "with {job_name}, {output_file} and {error_file} substituted.",
    )
    job.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate scripts but do not submit jobs.",
    )
    job.add_argument("--force", action="store_true", help="Rerun completed jobs.")
    job.add_argument(
        "--jobs",
        type=_common.check_bounded_dtype(int, 1),
        help="Number of jobs the datasets are spread over, each running its datasets "
        "in one process. Defaults to one job per dataset.",
    )

    parser.add_argument(
        "child",
        nargs="*",
        metavar="-- ARGS",
        help=f"Arguments forwarded verbatim to `pytme {tool.kind}`.",
    )
    return parser


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pytme batch",
        description="Batch runner for pytme.",
        formatter_class=_common.HelpFormatter,
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(
        dest="command",
        help="Available commands.",
        required=True,
        metavar=f"{{{','.join(TOOLS)}}}",
    )
    for tool in TOOLS.values():
        _add_tool_parser(subparsers, tool)

    # Name from pre 1.0 convention.
    renamed_parser = subparsers.add_parser("postprocess", add_help=False)
    renamed_parser.add_argument("child", nargs="*")

    return parser


def parse_args(argv: list[str] | None = None):
    parser = get_parser()
    argv = list(argv) if argv is not None else None
    known, extra = parser.parse_known_args(argv)

    if known.command == "postprocess":
        parser.error(
            "pytme batch postprocess was RENAMED in version 1.0. Use pytme batch pick."
        )

    if extra:
        parser.error(
            f"unrecognized arguments: {' '.join(extra)}. Arguments for "
            f"pytme {known.command} go after --, as in "
            f"`pytme batch {known.command} {TOOLS[known.command].example}`"
        )

    args = parser.parse_args(argv)
    if args.datasets is not None:
        with open(args.datasets) as f:
            args.datasets = [line.strip() for line in f if line.strip()]

    args.output_dir = args.output_dir.absolute()

    return args


def _prepare(tasks: list[Task], kind: str, tail: list[str]) -> list[Task]:
    """Exit on slots the user also set, then validate every task's command line."""
    if not tasks:
        return tasks

    child = child_parser(kind)
    owned = {option for task in tasks for option in task.slots()}
    conflicts = find_slot_conflicts(child, owned, tail)
    if conflicts:
        raise SystemExit(
            f"pytme batch: {', '.join(conflicts)} is supplied per dataset by batch. "
            "Remove it from the arguments after --, or drop the discovery pattern "
            "that fills it."
        )

    for task in tasks:
        task.validate(child)
    return tasks


def setup(args: argparse.Namespace) -> list[Task]:
    """Validated tasks of the subcommand ``args`` selects."""
    tool = TOOLS[args.command]
    patterns = {}
    for slot in tool.slots:
        given = getattr(args, slot.dest)
        patterns[slot.option] = [given] if isinstance(given, str) else list(given or [])

    _common.print_block(
        name="Discovering Dataset",
        data={
            slot.option: ", ".join(patterns[slot.option])
            for slot in tool.slots
            if patterns[slot.option]
        },
        logger=logger,
    )

    try:
        datasets = discover(tool, patterns, only=args.datasets)
    except ValueError as error:
        raise SystemExit(f"pytme batch: {error}") from error

    tasks = [
        Task(
            tool=tool,
            dataset=dataset,
            child_args=args.child,
            output_dir=args.output_dir,
        )
        for dataset in datasets
    ]
    return _prepare(tasks, tool.kind, args.child)


def spread(tasks: list[Task], jobs: int, script_dir: Path) -> list[TaskGroup]:
    """``tasks`` as at most ``jobs`` groups, each run in one process."""
    groups = []
    for index in range(min(jobs, len(tasks))):
        share = tasks[index::jobs]
        listing = script_dir / f"pytme_job_{index}.txt"
        lines = (shlex.join([task.tool.kind, *task.argv()]) for task in share)
        listing.write_text("".join(f"{line}\n" for line in lines))

        first, dataset = share[0], Dataset(f"job_{index}", [], {})
        groups.append(
            TaskGroup(first.tool, dataset, [], first.output_dir, listing=listing)
        )
    return groups


def main():
    _common.setup_logging()
    args = parse_args()
    _common.print_entry(logger)

    tasks = setup(args)
    if not tasks:
        logger.error("No files were found for task creation. Check your patterns.")
        sys.exit(1)

    submit_command = resolve_submit_command(args.submit_command)
    backend = ExecutionBackend(
        submit_command=submit_command,
        submit_args=args.submit_args,
        script_dir=args.script_dir,
        dry_run=args.dry_run,
        force=args.force,
        environment_setup=args.environment_setup,
    )
    _common.print_block(
        name="Submission",
        data={"Submit command": submit_command, "Scripts": backend.script_dir},
        logger=logger,
    )
    if args.jobs is not None:
        pending = [task for task in tasks if args.force or not task.output.exists()]
        finished = [task for task in tasks if task not in pending]
        tasks = finished + spread(pending, args.jobs, backend.script_dir)

    logger.info("\n" + "-" * 80)
    results = backend.submit_jobs(tasks)
    by_status = {"sent": [], "skipped": [], "failed": []}
    for task, (status, message) in zip(tasks, results):
        by_status[status].append((task.dataset_id, message))

    sent = len(by_status["sent"])
    if args.dry_run:
        logger.info(f"Dry run done. {sent} jobs would be sent to {submit_command}.")
    else:
        logger.info(f"Sent {sent} jobs to {submit_command}.")

    if by_status["skipped"]:
        logger.warning(f"Skipped {len(by_status['skipped'])} jobs:")
        for dataset_id, reason in by_status["skipped"]:
            logger.warning(f"  {dataset_id}: {reason}")

    if by_status["failed"]:
        logger.error(f"{len(by_status['failed'])} jobs failed:")
        for dataset_id, reason in by_status["failed"]:
            logger.error(f"  {dataset_id}: {reason}")
        sys.exit(1)


if __name__ == "__main__":
    main()
