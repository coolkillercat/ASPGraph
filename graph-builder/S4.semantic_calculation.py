"""
Compute semantic similarity between parameter and state nodes using multiple embedding backends.

This script generates two textual representations for each node:
    1. Raw descriptions (refined descriptions for parameters when available)
    2. Fingerprints that inject API/contextual clues

For each representation, embeddings are computed with the Qwen3-Embedding-8B
SentenceTransformer model, producing dense similarity graphs for downstream analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from HetreoGraph import HeteroGraph
from parameter_builder import GraphSemanticEmbeddingService, NodeSemanticRecord

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - handled at runtime
    load_dotenv = None

EDGE_TYPE_ORDER = ["param->param", "state->param", "state->state"]


def _normalize_prompt(value: Optional[str]) -> Optional[str]:
    """Convert CLI prompt strings into SentenceTransformer prompt names."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none"}:
        return None
    return value


def load_graph(pickle_path: str) -> HeteroGraph:
    """Load a pickled HeteroGraph from disk."""
    if not os.path.exists(pickle_path):
        raise FileNotFoundError(f"Graph file not found: {pickle_path}")

    with open(pickle_path, "rb") as f:
        graph = pickle.load(f)

    if not isinstance(graph, HeteroGraph):
        raise TypeError(f"Unexpected object type in pickle: {type(graph)}")

    return graph


def ensure_parent_dir(path: Path) -> None:
    """Ensure the parent directory for a file exists."""
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix for embedding vectors."""
    if embeddings.size == 0:
        return np.zeros((0, 0), dtype=np.float32)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-8, a_max=None)
    normalized = embeddings / norms
    return normalized @ normalized.T


def determine_edge_type(a: NodeSemanticRecord, b: NodeSemanticRecord) -> str:
    """Categorise the relationship type between two nodes."""
    if a.node_type == "parameter" and b.node_type == "parameter":
        return "param->param"
    if a.node_type == "state" and b.node_type == "state":
        return "state->state"
    if {"parameter", "state"} == {a.node_type, b.node_type}:
        return "state->param"
    return "other"


def record_to_json(record: NodeSemanticRecord) -> Dict[str, object]:
    """Convert NodeSemanticRecord to a JSON-serialisable structure."""
    return {
        "type": record.node_type,
        "index": record.node_idx,
        "label": record.label,
        "app_name": record.app_name,
        "api_labels": record.api_labels,
        "metadata": record.metadata,
    }


def summarise_scores(scores: List[float]) -> Dict[str, Optional[float]]:
    """Generate descriptive statistics for a list of scores."""
    if not scores:
        return {"count": 0, "mean": None, "std": None, "min": None, "p25": None, "median": None, "p75": None, "max": None}

    arr = np.asarray(scores, dtype=np.float32)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(arr.max()),
    }


def print_summary(title: str, summary: Dict[str, Dict[str, Optional[float]]]) -> None:
    """Pretty-print summary statistics by edge type."""
    print(f"\n{title}")
    for edge_type in EDGE_TYPE_ORDER + sorted(set(summary.keys()) - set(EDGE_TYPE_ORDER)):
        stats = summary.get(edge_type, {"count": 0})
        count = stats.get("count", 0)
        if not count:
            print(f"  {edge_type:<15} count=0")
            continue
        print(
            f"  {edge_type:<15} count={count:<7d} "
            f"mean={stats['mean']:.4f} std={stats['std']:.4f} "
            f"min={stats['min']:.4f} p25={stats['p25']:.4f} "
            f"median={stats['median']:.4f} p75={stats['p75']:.4f} max={stats['max']:.4f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute semantic similarity between parameter and state nodes using Qwen embeddings via SentenceTransformer."
    )
  
    default_input = "graph-builder/cache/refined_graph_with_states_and_params.pkl"
    default_output = "graph-builder/cache/semantic_similarity.jsonl"
    default_summary = "graph-builder/cache/semantic_similarity_summary.json"

    parser.add_argument("--input", type=str, default=default_input, help=f"Input graph pickle (default: {default_input})")
    parser.add_argument(
        "--output-jsonl",
        type=str,
        default=default_output,
        help=f"Where to write pairwise similarities (JSONL, default: {default_output})",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=default_summary,
        help=f"Where to write summary statistics (JSON, default: {default_summary})",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="Qwen/Qwen3-Embedding-8B",
        help="SentenceTransformer model name/path to use.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for SentenceTransformer encoding.")
    parser.add_argument(
        "--description-prompt",
        type=str,
        default="query",
        help="Prompt name to use when encoding node descriptions (use None for no prompt).",
    )
    parser.add_argument(
        "--fingerprint-prompt",
        type=str,
        default=None,
        help="Prompt name to use when encoding fingerprints (default: None).",
    )
    parser.add_argument(
        "--flash-attention",
        action="store_true",
        help="Enable flash_attention_2 via model_kwargs.",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help="Optional device map to pass to SentenceTransformer (e.g., 'auto').",
    )
    parser.add_argument(
        "--padding-side",
        type=str,
        default="left",
        help="Tokenizer padding side (default: left).",
    )
    parser.add_argument(
        "--include-input-parameters",
        action="store_true",
        help="Include input parameters (source != 'output') in the semantic analysis.",
    )
    parser.add_argument("--skip-parameters", action="store_true", help="Exclude parameter nodes from the analysis.")
    parser.add_argument("--skip-states", action="store_true", help="Exclude state nodes from the analysis.")
    parser.add_argument(
        "--node-limit",
        type=int,
        default=None,
        help="Optional limit on the number of nodes processed (useful for debugging).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if load_dotenv is not None:
        load_dotenv()

    print(f"[SemanticCalculation] Loading graph from {args.input}")
    graph = load_graph(args.input)

    model_kwargs: Dict[str, Any] = {}
    tokenizer_kwargs: Dict[str, Any] = {}

    if args.flash_attention:
        model_kwargs["attn_implementation"] = "flash_attention_2"
    if args.device_map:
        model_kwargs["device_map"] = args.device_map
    if args.padding_side:
        tokenizer_kwargs["padding_side"] = args.padding_side

    description_prompt = _normalize_prompt(args.description_prompt)
    fingerprint_prompt = _normalize_prompt(args.fingerprint_prompt)

    semantic_service = GraphSemanticEmbeddingService(
        graph=graph,
        model_name=args.embedding_model,
        batch_size=args.batch_size,
        description_prompt=description_prompt,
        fingerprint_prompt=fingerprint_prompt,
        model_kwargs=model_kwargs or None,
        tokenizer_kwargs=tokenizer_kwargs or None,
    )

    records = semantic_service.collect_records(
        include_parameters=not args.skip_parameters,
        include_states=not args.skip_states,
        only_output_parameters=not args.include_input_parameters,
    )

    if args.node_limit is not None:
        records = records[: max(0, args.node_limit)]

    if not records:
        print("[SemanticCalculation] No nodes selected for similarity computation. Terminating.")
        return

    print(f"[SemanticCalculation] Generated semantic texts for {len(records)} nodes")

    print("[SemanticCalculation] Embedding description texts with Qwen SentenceTransformer")
    desc_embeddings = semantic_service.embed_descriptions(records, normalize=True)

    print("[SemanticCalculation] Embedding fingerprint texts with Qwen SentenceTransformer")
    fingerprint_embeddings = semantic_service.embed_fingerprints(records, normalize=True)

    print("[SemanticCalculation] Computing similarity matrices")
    desc_similarity = cosine_similarity_matrix(desc_embeddings)
    fingerprint_similarity = cosine_similarity_matrix(fingerprint_embeddings)

    print("[SemanticCalculation] Aggregating pairwise similarities")
    desc_buckets: Dict[str, List[float]] = {edge_type: [] for edge_type in EDGE_TYPE_ORDER}
    fingerprint_buckets: Dict[str, List[float]] = {edge_type: [] for edge_type in EDGE_TYPE_ORDER}

    output_jsonl_path = Path(args.output_jsonl) if args.output_jsonl else None
    summary_json_path = Path(args.summary_json) if args.summary_json else None
    output_file = None

    if output_jsonl_path is not None:
        ensure_parent_dir(output_jsonl_path)
        output_file = output_jsonl_path.open("w", encoding="utf-8")

    node_count = len(records)
    pair_total = node_count * (node_count - 1) // 2
    processed_pairs = 0

    for i in range(node_count):
        for j in range(i + 1, node_count):
            record_a = records[i]
            record_b = records[j]
            edge_type = determine_edge_type(record_a, record_b)

            desc_score = float(desc_similarity[i, j])
            fp_score = float(fingerprint_similarity[i, j])

            desc_buckets.setdefault(edge_type, []).append(desc_score)
            fingerprint_buckets.setdefault(edge_type, []).append(fp_score)

            if output_file is not None:
                entry = {
                    "node_a": record_to_json(record_a),
                    "node_b": record_to_json(record_b),
                    "edge_type": edge_type,
                    "description_similarity": desc_score,
                    "fingerprint_similarity": fp_score,
                }
                output_file.write(json.dumps(entry) + "\n")

            processed_pairs += 1
            if processed_pairs % 10000 == 0 or processed_pairs == pair_total:
                print(f"[SemanticCalculation] Processed {processed_pairs:,}/{pair_total:,} pairs", end="\r")

    if output_file is not None:
        output_file.close()
        print(f"\n[SemanticCalculation] Pairwise similarities written to {output_jsonl_path}")
    else:
        print()

    desc_summary = {edge_type: summarise_scores(scores) for edge_type, scores in desc_buckets.items()}
    fingerprint_summary = {edge_type: summarise_scores(scores) for edge_type, scores in fingerprint_buckets.items()}

    print_summary("Description similarity distribution", desc_summary)
    print_summary("Fingerprint similarity distribution", fingerprint_summary)

    if summary_json_path is not None:
        ensure_parent_dir(summary_json_path)
        with summary_json_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "node_count": node_count,
                    "pair_count": pair_total,
                    "description_summary": desc_summary,
                    "fingerprint_summary": fingerprint_summary,
                },
                f,
                indent=2,
            )
        print(f"[SemanticCalculation] Summary statistics written to {summary_json_path}")

    print("[SemanticCalculation] Completed semantic similarity analysis.")


if __name__ == "__main__":
    main()

