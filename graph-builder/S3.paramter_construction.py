"""
Script to refine API response parameter nodes and save an updated graph.

Usage:
    python graph-builder/S3.paramter_construction.py \
        --input graph-builder/cache/refined_graph_with_states.pkl \
        --output graph-builder/cache/refined_graph_with_states_and_params.pkl \
        --batch-size 10

Requires OPENAI_API_KEY environment variable or --openai-api-key argument.
"""

import argparse
import os
import pickle
from pathlib import Path
from typing import Optional

from HetreoGraph import HeteroGraph
from parameter_builder import ResponseParameterRefiner, DEFAULT_PARAMETER_REFINEMENT_MODEL

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - handled at runtime
    load_dotenv = None


def load_graph(pickle_path: str) -> HeteroGraph:
    """Load a pickled HeteroGraph from disk."""
    if not os.path.exists(pickle_path):
        raise FileNotFoundError(f"Graph file not found: {pickle_path}")

    with open(pickle_path, "rb") as file:
        graph = pickle.load(file)

    if not isinstance(graph, HeteroGraph):
        raise TypeError(f"Unexpected object type in pickle: {type(graph)}")

    return graph


def save_graph(graph: HeteroGraph, output_path: str) -> None:
    """Persist a HeteroGraph to disk via pickle."""
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as file:
        pickle.dump(graph, file)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Refine response parameters in an AppWorld heterogeneous graph."
    )

    default_input = "graph-builder/cache/refined_graph_with_states.pkl"
    default_output = "graph-builder/cache/refined_graph_with_states_and_params.pkl"

    parser.add_argument(
        "--input",
        type=str,
        default=default_input,
        help=f"Path to input graph pickle (default: {default_input})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=default_output,
        help=f"Path to save refined graph pickle (default: {default_output})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Maximum number of parameters per LLM request (default: 10).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run refinement even for parameters that already have refined metadata.",
    )
    parser.add_argument(
        "--api-limit",
        type=int,
        default=None,
        help="Optional limit on number of APIs to process (useful for testing).",
    )
    parser.add_argument(
        "--openai-api-key",
        type=str,
        default=None,
        help="Optional OpenAI API key (otherwise OPENAI_API_KEY env var is used).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_PARAMETER_REFINEMENT_MODEL,
        help=f"OpenAI model to use (default: {DEFAULT_PARAMETER_REFINEMENT_MODEL}).",
    )

    return parser.parse_args()


def main() -> None:
    """Entry point for refining response parameters."""
    args = parse_args()

    print(f"[ParameterConstruction] Loading graph from {args.input}")
    graph = load_graph(args.input)

    if load_dotenv is not None:
        load_dotenv()

    openai_key: Optional[str] = args.openai_api_key or os.getenv("OPENAI_API_KEY")
    if not openai_key:
        raise ValueError(
            "OpenAI API key not provided. Supply via --openai-api-key or set OPENAI_API_KEY environment variable."
        )

    refiner = ResponseParameterRefiner(
        graph=graph,
        openai_api_key=openai_key,
        model=args.model,
    )

    print(
        "[ParameterConstruction] Refining response parameters "
        f"(batch_size={args.batch_size}, skip_existing={not args.force})"
    )

    stats = refiner.refine_all_response_parameters(
        batch_size=args.batch_size,
        skip_existing=not args.force,
        api_limit=args.api_limit,
    )

    print(
        "[ParameterConstruction] Refinement summary:\n"
        f"  APIs processed: {stats['apis_processed']} / {stats['apis_total']}\n"
        f"  APIs with refinements: {stats['apis_with_refinements']}\n"
        f"  Parameters considered: {stats['parameters_considered']}\n"
        f"  Parameters skipped (existing): {stats['parameters_skipped_existing']}\n"
        f"  Parameters refined: {stats['parameters_refined']}\n"
        f"  Batches invoked: {stats['batches_invoked']}\n"
        f"  Failures: {stats['failures']}"
    )

    print(f"[ParameterConstruction] Saving refined graph to {args.output}")
    save_graph(graph, args.output)
    print("[ParameterConstruction] Done.")


if __name__ == "__main__":
    main()


