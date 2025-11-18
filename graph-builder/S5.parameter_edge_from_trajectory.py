from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from API_wrapper import ProvMeta
from World_wrapper import WorldWrapper

LOGGER = logging.getLogger(__name__)

DEFAULT_EXPERIMENT_NAME = "parameter_edge_replay"
DEFAULT_TASKS_ROOT = Path("experiments") / "outputs" / "legacy_react_code_agent" / "openai" / "gpt-4o-2024-05-13" / "train" / "tasks"
DEFAULT_CACHE_DIR = Path("graph-builder") / "cache" / "parameter_edges"

PYTHON_CODE_BLOCK_RE = re.compile(r"```python\s*\r?\n(.*?)```", re.DOTALL)


def extract_python_blocks(markdown_text: str) -> List[str]:
    """Extract python code blocks from the environment log markdown."""
    blocks = []
    for match in PYTHON_CODE_BLOCK_RE.finditer(markdown_text):
        code = match.group(1)
        # A python block is followed by a blank line and the output block.
        # Remove the trailing ``` if captured and strip extra whitespace.
        code = code.strip()
        if code:
            blocks.append(code)
    return blocks


def discover_tasks(tasks_root: Path) -> List[str]:
    """Return sorted list of task ids in the given directory."""
    if not tasks_root.exists():
        raise FileNotFoundError(f"Tasks directory not found: {tasks_root}")
    task_ids = sorted(entry.name for entry in tasks_root.iterdir() if entry.is_dir())
    return task_ids


def serialize_prov_meta(meta: object) -> Dict[str, object] | None:
    if isinstance(meta, ProvMeta):
        return {
            "app": meta.app,
            "api": meta.api,
            "call_id": meta.call_id,
            "path": list(meta.path),
        }
    return None


def serialize_edges(edges: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    serialized: List[Dict[str, object]] = []
    for edge in edges:
        raw_names = edge.get("bridge_var_names", [])
        if isinstance(raw_names, set):
            bridge_var_names = sorted(raw_names)
        elif isinstance(raw_names, (list, tuple)):
            bridge_var_names = list(raw_names)
        else:
            bridge_var_names = [raw_names] if raw_names else []

        raw_snippets = edge.get("bridge_snippets", [])
        if isinstance(raw_snippets, (list, tuple, set)):
            bridge_snippets = list(raw_snippets)
        elif raw_snippets:
            bridge_snippets = [raw_snippets]
        else:
            bridge_snippets = []

        dst = edge.get("dst")
        dst_payload = dict(dst) if isinstance(dst, dict) else None
        serialized.append(
            {
                "src_meta": serialize_prov_meta(edge.get("src_meta")),
                "dst": dst_payload,
                "bridge_var_names": bridge_var_names,
                "bridge_snippets": bridge_snippets,
                "cell_index": edge.get("cell_index"),
            }
        )
    return serialized


def serialize_annotation_events(events: Iterable[object]) -> List[Dict[str, object]]:
    payload: List[Dict[str, object]] = []
    for event in events:
        event_dict = asdict(event)
        edge_range = event_dict.get("edge_range")
        if isinstance(edge_range, tuple):
            event_dict["edge_range"] = list(edge_range)
        payload.append(event_dict)
    return payload


def replay_task(
    task_id: str,
    *,
    tasks_root: Path,
    output_dir: Path,
    experiment_name: str,
    overwrite: bool,
) -> Dict[str, object]:
    log_path = tasks_root / task_id / "logs" / "environment_io.md"
    if not log_path.exists():
        raise FileNotFoundError(f"environment_io.md not found for task {task_id}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{task_id}.json"
    if output_path.exists() and not overwrite:
        LOGGER.info("Skipping %s (already processed)", task_id)
        with output_path.open(encoding="utf-8") as file:
            return json.load(file)

    markdown = log_path.read_text(encoding="utf-8")
    code_blocks = extract_python_blocks(markdown)
    if not code_blocks:
        raise ValueError(f"No python code blocks found in log for task {task_id}")

    LOGGER.info("Replaying %s (%d code blocks)", task_id, len(code_blocks))
    world = WorldWrapper(task_id=task_id, experiment_name=experiment_name)

    try:
        for index, code in enumerate(code_blocks, start=1):
            LOGGER.debug("Task %s executing block %d", task_id, index)
            world.execute(code)

        edges_payload = serialize_edges(world.recorder.edges)
        events_payload = serialize_annotation_events(world.annotation_events)
        payload = {
            "task_id": task_id,
            "edge_count": len(edges_payload),
            "cell_count": len(world.cell_history),
            "cell_history": world.cell_history,
            "edges": edges_payload,
            "annotation_events": events_payload,
        }
    finally:
        world.close()

    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOGGER.info("Saved %s (%d edges)", output_path, len(edges_payload))
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay AppWorld logs and extract parameter edges.")
    parser.add_argument(
        "--tasks-root",
        type=Path,
        default=DEFAULT_TASKS_ROOT,
        help="Directory containing task folders with environment logs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory to store serialized edge annotations.",
    )
    parser.add_argument(
        "--experiment-name",
        default=DEFAULT_EXPERIMENT_NAME,
        help="Experiment name passed to AppWorld environment.",
    )
    parser.add_argument(
        "--task",
        action="append",
        dest="tasks",
        help="Specific task id to process. Can be provided multiple times.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N tasks.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute results even if cache already exists.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper()))

    tasks: List[str]
    if args.tasks:
        tasks = args.tasks
    else:
        tasks = discover_tasks(args.tasks_root)
        if args.limit:
            tasks = tasks[: args.limit]

    if not tasks:
        LOGGER.warning("No tasks to process.")
        return

    LOGGER.info("Processing %d task(s)", len(tasks))
    for task_id in tasks:
        try:
            replay_task(
                task_id,
                tasks_root=args.tasks_root,
                output_dir=args.output_dir,
                experiment_name=args.experiment_name,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            LOGGER.exception("Failed to process task %s: %s", task_id, exc)


if __name__ == "__main__":
    main()


