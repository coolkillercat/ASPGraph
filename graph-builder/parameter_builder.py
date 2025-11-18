"""
Parameter refinement utilities for AppWorld response parameter nodes.

This module refines output (response) parameter nodes within a HeteroGraph by
calling an OpenAI LLM (gpt-4o-mini) and enriching nodes with concise, descriptive
metadata. The refinements mirror the approach used for state refinement and are
intended to run after `appworld_loader.py` and `state_builder.py` have populated
the graph.
"""

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from HetreoGraph import HeteroGraph

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - handled at runtime
    print("Warning: openai package not found. Install it with: pip install openai")
    OpenAI = None

try:
    from pydantic import BaseModel, Field, validator
except ImportError:  # pragma: no cover - handled at runtime
    print("Warning: pydantic package not found. Install it with: pip install pydantic")
    BaseModel = None
    Field = None
    validator = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - handled at runtime
    SentenceTransformer = None

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - handled at runtime
    load_dotenv = None

# Default OpenAI model for parameter refinement
DEFAULT_PARAMETER_REFINEMENT_MODEL = "gpt-4o-mini"

# Prompt template location
_PARAMETER_BUILDER_DIR = Path(__file__).parent
_PROMPT_TEMPLATE_PATH = _PARAMETER_BUILDER_DIR / "prompts" / "parameter_refinement_prompt.txt"


def _chunk_sequence(items: Sequence[Any], chunk_size: int) -> Iterable[Sequence[Any]]:
    """Yield successive chunks from `items` with maximum length `chunk_size`."""
    for start in range(0, len(items), chunk_size):
        yield items[start:start + chunk_size]


def _build_parameter_api_map(graph: HeteroGraph) -> Dict[int, List[int]]:
    """Map parameter node indices to associated API node indices."""
    mapping: Dict[int, set] = defaultdict(set)

    for api_idx, param_idx in graph.edges.get(("api", "has_output_param", "parameter"), []):
        mapping[param_idx].add(api_idx)

    for api_idx, param_idx in graph.edges.get(("api", "has_input_param", "parameter"), []):
        mapping[param_idx].add(api_idx)

    return {param_idx: sorted(api_indices) for param_idx, api_indices in mapping.items()}


def _build_state_api_map(graph: HeteroGraph) -> Dict[int, List[int]]:
    """Map state node indices to the APIs that produce them."""
    mapping: Dict[int, set] = defaultdict(set)

    for api_idx, state_idx in graph.edges.get(("api", "returns_state", "state"), []):
        mapping[state_idx].add(api_idx)

    return {state_idx: sorted(api_indices) for state_idx, api_indices in mapping.items()}


class ParameterRefinementItem(BaseModel):  # type: ignore[misc]
    """Structured response describing a single refined parameter."""

    original_name: str = Field(
        description="Original parameter path exactly as provided (including any '->' markers)."
    )
    refined_name: str = Field(
        description="Concise, human-readable name in snake_case or camelCase (no spaces)."
    )
    refined_description: str = Field(
        description="Very short (<=25 words) natural language description of the parameter."
    )

    if validator:  # pragma: no branch - optional during import failure

        @validator("original_name", "refined_name", "refined_description")
        def _strip_whitespace(cls, value: str) -> str:
            """Trim whitespace from string fields."""
            return value.strip()


class ParameterRefinementBatchResponse(BaseModel):  # type: ignore[misc]
    """Structured response for a batch of parameter refinements."""

    parameters: List[ParameterRefinementItem] = Field(
        description="List of refined parameter entries corresponding to the provided parameters."
    )


class ResponseParameterRefiner:
    """
    Refines response parameter nodes associated with AppWorld APIs.

    Workflow:
        1. Collect output parameter nodes for each API.
        2. Batch parameters (<= batch_size) and call gpt-4o-mini with structured prompts.
        3. Update parameter nodes with refined names/descriptions.

    Attributes written to parameter nodes:
        - refined_name
        - refined_description
        - description (only if previously empty)
        - refinement_model
        - refined_at (UTC ISO timestamp)
    """

    def __init__(
        self,
        graph: HeteroGraph,
        openai_api_key: Optional[str] = None,
        model: str = DEFAULT_PARAMETER_REFINEMENT_MODEL,
    ):
        if OpenAI is None:
            raise ImportError("openai package is required. Install with: pip install openai")
        if BaseModel is None:
            raise ImportError("pydantic package is required. Install with: pip install pydantic")

        self.graph = graph
        self.model = model

        if load_dotenv is not None:
            load_dotenv()

        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass openai_api_key."
            )

        self.client = OpenAI(api_key=api_key)
        self._prompt_template = self._load_prompt_template()

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------
    def refine_all_response_parameters(
        self,
        batch_size: int = 10,
        skip_existing: bool = True,
        api_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Refine response parameter nodes for all APIs in the graph.

        Args:
            batch_size: Maximum number of parameters to send per LLM request (default: 10).
            skip_existing: If True, skip parameters that already have `refined_name`.
            api_limit: Optional limit on number of APIs to process (useful for testing).

        Returns:
            Summary statistics dictionary.
        """
        api_nodes = self.graph.nodes.get("api", [])
        stats = {
            "apis_total": len(api_nodes),
            "apis_processed": 0,
            "apis_with_refinements": 0,
            "parameters_considered": 0,
            "parameters_skipped_existing": 0,
            "parameters_refined": 0,
            "batches_invoked": 0,
            "failures": 0,
        }

        if not api_nodes:
            return stats

        for api_idx, api_node in enumerate(api_nodes):
            if api_limit is not None and stats["apis_processed"] >= api_limit:
                break

            refinement_stats = self.refine_parameters_for_api(
                api_idx=api_idx,
                batch_size=batch_size,
                skip_existing=skip_existing,
            )

            stats["apis_processed"] += 1
            stats["parameters_considered"] += refinement_stats["parameters_considered"]
            stats["parameters_skipped_existing"] += refinement_stats["parameters_skipped_existing"]
            stats["parameters_refined"] += refinement_stats["parameters_refined"]
            stats["batches_invoked"] += refinement_stats["batches_invoked"]
            stats["failures"] += refinement_stats["failures"]

            if refinement_stats["parameters_refined"] > 0:
                stats["apis_with_refinements"] += 1

        return stats

    def refine_parameters_for_api(
        self,
        api_idx: int,
        batch_size: int = 10,
        skip_existing: bool = True,
    ) -> Dict[str, int]:
        """
        Refine response parameter nodes for a specific API.

        Args:
            api_idx: Index of the API node in the graph.
            batch_size: Maximum parameters per LLM request.
            skip_existing: If True, skip any parameter node that already has `refined_name`.

        Returns:
            Dictionary with per-API statistics.
        """
        stats = {
            "parameters_considered": 0,
            "parameters_skipped_existing": 0,
            "parameters_refined": 0,
            "batches_invoked": 0,
            "failures": 0,
        }

        api_node = self.graph.get_node("api", api_idx)
        if api_node is None:
            return stats

        parameter_nodes, total_count, skipped_count = self._collect_output_parameter_nodes(
            api_idx=api_idx,
            skip_existing=skip_existing,
        )

        stats["parameters_considered"] = total_count
        stats["parameters_skipped_existing"] = skipped_count

        if not parameter_nodes:
            return stats

        api_context = {
            "app_name": api_node.attributes.get("app_name", ""),
            "api_name": api_node.attributes.get("api_name", ""),
            "method": api_node.attributes.get("method", ""),
            "path": api_node.attributes.get("path", ""),
            "description": api_node.attributes.get("description", ""),
        }

        batches = list(_chunk_sequence(parameter_nodes, batch_size))
        for batch in batches:
            try:
                refinement_map = self._call_llm_for_batch(api_context, batch)
            except Exception as exc:  # pragma: no cover - runtime logging
                stats["failures"] += 1
                print(
                    f"[ParameterRefiner] Error refining parameters for API "
                    f"{api_context.get('api_name')} ({api_context.get('app_name')}): {exc}"
                )
                refinement_map = self._fallback_refinement(batch)

            stats["batches_invoked"] += 1

            for param_idx, node in batch:
                original_name = node.attributes.get("name") or ""
                refinement = refinement_map.get(original_name)
                if not refinement:
                    continue

                self._apply_refinement(node, refinement)
                stats["parameters_refined"] += 1

        return stats

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------
    def _load_prompt_template(self) -> str:
        """Load the prompt template from disk or fall back to default."""
        try:
            with open(_PROMPT_TEMPLATE_PATH, "r", encoding="utf-8") as file:
                return file.read()
        except FileNotFoundError:
            print(
                f"Warning: Parameter refinement prompt template not found at {_PROMPT_TEMPLATE_PATH}. "
                "Using built-in default template."
            )
            return (
                "Refine the following API response parameters.\n\n"
                "Application: {app_name}\n"
                "API Name: {api_name}\n"
                "HTTP Method: {method}\n"
                "Endpoint Path: {path}\n"
                "API Description: {description}\n\n"
                "Notes:\n"
                "- The '->' marker in parameter names indicates nested fields in the JSON response.\n"
                "- Each refined name must stay unique within this API and must be concise.\n"
                "- Preserve factual meaning; do not invent attributes.\n"
                "- Provide a very short (<=25 words) refined description focusing on what the value represents.\n\n"
                "Parameters:\n"
                "{parameters_block}\n\n"
                "Respond in JSON matching this schema:\n"
                "{{\n"
                '  "parameters": [\n'
                "    {{\n"
                '      "original_name": "<exact original name>",\n'
                '      "refined_name": "<concise descriptive name>",\n'
                '      "refined_description": "<very short description>"\n'
                "    }}\n"
                "  ]\n"
                "}}\n"
            )
    def _collect_output_parameter_nodes(
        self,
        api_idx: int,
        skip_existing: bool,
    ) -> Tuple[List[Tuple[int, Any]], int, int]:
        """
        Collect (index, node) tuples for output parameters of the given API.

        Returns:
            (parameter_nodes, total_count, skipped_count)
        """
        parameter_nodes: List[Tuple[int, Any]] = []
        total_count = 0
        skipped_count = 0

        edge_key = ("api", "has_output_param", "parameter")
        for src_idx, param_idx in self.graph.edges.get(edge_key, []):
            if src_idx != api_idx:
                continue

            node = self.graph.get_node("parameter", param_idx)
            if node is None:
                continue

            if node.attributes.get("source") != "output":
                continue

            total_count += 1

            if skip_existing and node.attributes.get("refined_name"):
                skipped_count += 1
                continue

            parameter_nodes.append((param_idx, node))

        return parameter_nodes, total_count, skipped_count

    def _call_llm_for_batch(
        self,
        api_context: Dict[str, Any],
        batch: Sequence[Tuple[int, Any]],
    ) -> Dict[str, Dict[str, str]]:
        """Call OpenAI to refine a batch of parameter nodes."""
        prompt = self._build_prompt(api_context, batch)

        try:
            response = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert technical writer helping to improve API "
                            "documentation. Refine response parameter names and provide "
                            "concise descriptions while preserving semantics."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                response_format=ParameterRefinementBatchResponse,
            )

            message = response.choices[0].message

            if getattr(message, "refusal", None):
                raise RuntimeError(f"Model refused request: {message.refusal}")

            if getattr(message, "parsed", None):
                parsed = message.parsed
            else:
                raise RuntimeError("No structured response returned by model.")

        except AttributeError:
            # Fallback for older OpenAI clients without beta.parse
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert technical writer helping to improve API "
                            "documentation. Refine response parameter names and provide "
                            "concise descriptions while preserving semantics."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
            )

            try:
                content = response.choices[0].message.content or "{}"
                parsed_json = json.loads(content)
                parsed = ParameterRefinementBatchResponse(**parsed_json)
            except Exception as exc:  # pragma: no cover - runtime logging
                raise RuntimeError(f"Failed to parse LLM response: {exc}") from exc

        return {
            item.original_name: {
                "refined_name": item.refined_name,
                "refined_description": item.refined_description,
            }
            for item in parsed.parameters
        }

    def _build_prompt(
        self,
        api_context: Dict[str, Any],
        batch: Sequence[Tuple[int, Any]],
    ) -> str:
        """Construct the user prompt for a batch of parameter nodes."""
        app_name = api_context.get("app_name", "")
        api_name = api_context.get("api_name", "")
        method = api_context.get("method", "")
        path = api_context.get("path", "")
        description = api_context.get("description", "")

        lines = []
        for idx, (_, node) in enumerate(batch, start=1):
            attributes = node.attributes
            original_name = attributes.get("name", "")
            param_type = attributes.get("type", "text")
            existing_desc = attributes.get("description") or "No description provided."
            lines.append(
                f"{idx}. original_name: {original_name}\n"
                f"   type: {param_type}\n"
                f"   existing_description: {existing_desc}"
            )

        parameters_block = "\n".join(lines) if lines else "(no parameters provided)"

        prompt = self._prompt_template.format(
            app_name=app_name or "Unknown application",
            api_name=api_name or "Unknown API",
            method=method or "UNKNOWN",
            path=path or "Unknown path",
            description=description or "No description provided.",
            parameters_block=parameters_block,
        )

        return prompt

    def _apply_refinement(self, node: Any, refinement: Dict[str, str]) -> None:
        """Update a parameter node with refinement fields."""
        refined_name = refinement.get("refined_name", "").strip()
        refined_description = refinement.get("refined_description", "").strip()

        if refined_name:
            node.attributes["refined_name"] = refined_name
        if refined_description:
            node.attributes["refined_description"] = refined_description
            if not node.attributes.get("description"):
                node.attributes["description"] = refined_description

        node.attributes["refinement_model"] = self.model
        node.attributes["refined_at"] = datetime.utcnow().isoformat() + "Z"

    def _fallback_refinement(
        self,
        batch: Sequence[Tuple[int, Any]],
    ) -> Dict[str, Dict[str, str]]:
        """
        Provide a conservative fallback if the LLM call fails.

        Returns:
            Mapping of original_name to default refinement data.
        """
        fallback: Dict[str, Dict[str, str]] = {}
        for _, node in batch:
            original_name = node.attributes.get("name") or ""
            fallback[original_name] = {
                "refined_name": original_name,
                "refined_description": node.attributes.get("description")
                or "Response parameter from API output.",
            }
        return fallback


@dataclass
class NodeSemanticRecord:
    """Container for semantic text representations of graph nodes."""

    node_type: str
    node_idx: int
    label: str
    description: str
    fingerprint: str
    app_name: Optional[str] = None
    api_labels: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class GraphSemanticEmbeddingService:
    """
    Build semantic records for graph nodes and embed them using a SentenceTransformer backend.
    """

    def __init__(
        self,
        graph: HeteroGraph,
        model_name: str = "Qwen/Qwen3-Embedding-8B",
        batch_size: int = 32,
        description_prompt: Optional[str] = "query",
        fingerprint_prompt: Optional[str] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        tokenizer_kwargs: Optional[Dict[str, Any]] = None,
        trust_remote_code: bool = True,
    ):
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers package is required. Install it with: pip install sentence-transformers")

        self.graph = graph
        self._parameter_api_map: Dict[int, List[int]] = _build_parameter_api_map(graph)
        self._state_api_map: Dict[int, List[int]] = _build_state_api_map(graph)

        model_kwargs = dict(model_kwargs or {})
        tokenizer_kwargs = dict(tokenizer_kwargs or {})

        self.model = SentenceTransformer(
            model_name,
            model_kwargs=model_kwargs,
            tokenizer_kwargs=tokenizer_kwargs,
            trust_remote_code=trust_remote_code,
        )
        self.batch_size = max(1, batch_size)
        self.description_prompt = description_prompt
        self.fingerprint_prompt = fingerprint_prompt

    # ------------------------------------------------------------------
    # Semantic record helpers
    # ------------------------------------------------------------------
    def collect_records(
        self,
        include_parameters: bool = True,
        include_states: bool = True,
        only_output_parameters: bool = True,
    ) -> List[NodeSemanticRecord]:
        """Collect semantic records for selected node types."""
        records: List[NodeSemanticRecord] = []

        if include_parameters:
            records.extend(self._collect_parameter_records(only_output=only_output_parameters))
        if include_states:
            records.extend(self._collect_state_records())

        return records

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------
    def encode_texts(
        self,
        texts: List[str],
        prompt_name: Optional[str] = None,
        normalize: bool = False,
    ) -> np.ndarray:
        """Encode arbitrary texts using the configured SentenceTransformer."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        encode_kwargs: Dict[str, Any] = {
            "batch_size": self.batch_size,
            "convert_to_numpy": True,
            "normalize_embeddings": False,
            "show_progress_bar": False,
        }
        if prompt_name is not None:
            encode_kwargs["prompt_name"] = prompt_name

        embeddings = self.model.encode(texts, **encode_kwargs).astype(np.float32)

        if normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.clip(norms, a_min=1e-8, a_max=None)
            embeddings = embeddings / norms

        return embeddings

    def embed_descriptions(
        self,
        records: Sequence[NodeSemanticRecord],
        prompt_name: Optional[str] = None,
        normalize: bool = False,
    ) -> np.ndarray:
        """Embed descriptions from semantic records."""
        prompt = self.description_prompt if prompt_name is None else prompt_name
        texts = [record.description for record in records]
        return self.encode_texts(texts, prompt_name=prompt, normalize=normalize)

    def embed_fingerprints(
        self,
        records: Sequence[NodeSemanticRecord],
        prompt_name: Optional[str] = None,
        normalize: bool = False,
    ) -> np.ndarray:
        """Embed fingerprints from semantic records."""
        prompt = self.fingerprint_prompt if prompt_name is None else prompt_name
        texts = [record.fingerprint for record in records]
        return self.encode_texts(texts, prompt_name=prompt, normalize=normalize)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _collect_parameter_records(self, only_output: bool) -> List[NodeSemanticRecord]:
        """Generate semantic records for parameter nodes."""
        records: List[NodeSemanticRecord] = []

        parameter_nodes = self.graph.nodes.get("parameter", [])
        if not parameter_nodes:
            return records

        for param_idx, node in enumerate(parameter_nodes):
            if only_output and node.attributes.get("source") != "output":
                continue

            desc = (
                self._clean_text(node.attributes.get("refined_description"))
                or self._clean_text(node.attributes.get("description"))
            )
            if not desc:
                desc = "No description available."

            refined_name = self._clean_text(node.attributes.get("refined_name"))
            fallback_name = self._clean_text(node.attributes.get("name")) or f"parameter_{param_idx}"
            label = refined_name or fallback_name

            api_indices = self._parameter_api_map.get(param_idx, [])
            api_labels = self._get_api_labels(api_indices) or ["unknown API"]
            fingerprint = f"{label} is related to {', '.join(api_labels)}. {desc}".strip()

            metadata = {
                "source": node.attributes.get("source"),
                "type": node.attributes.get("type"),
                "required": node.attributes.get("required"),
                "refined_name": refined_name or None,
                "original_name": self._clean_text(node.attributes.get("name")),
            }

            records.append(
                NodeSemanticRecord(
                    node_type="parameter",
                    node_idx=param_idx,
                    label=label,
                    description=desc,
                    fingerprint=fingerprint,
                    app_name=self._get_primary_app_name(api_indices),
                    api_labels=api_labels,
                    metadata=metadata,
                )
            )

        return records

    def _collect_state_records(self) -> List[NodeSemanticRecord]:
        """Generate semantic records for state nodes."""
        records: List[NodeSemanticRecord] = []

        state_nodes = self.graph.nodes.get("state", [])
        if not state_nodes:
            return records

        for state_idx, node in enumerate(state_nodes):
            desc = self._clean_text(node.attributes.get("description"))
            if not desc:
                desc = "No description available."

            state_name = self._clean_text(node.attributes.get("state_name")) or f"state_{state_idx}"
            api_indices = self._state_api_map.get(state_idx, [])
            api_labels = self._get_api_labels(api_indices) or ["unknown API"]
            status_label = "success" if node.attributes.get("is_success_status") else "non-success"

            prefix = f"{state_name} ({status_label}) is produced by {', '.join(api_labels)}."
            fingerprint = f"{prefix} {desc}".strip()

            records.append(
                NodeSemanticRecord(
                    node_type="state",
                    node_idx=state_idx,
                    label=state_name,
                    description=desc,
                    fingerprint=fingerprint,
                    app_name=self._get_primary_app_name(api_indices),
                    api_labels=api_labels,
                    metadata={
                        "is_success_status": bool(node.attributes.get("is_success_status")),
                    },
                )
            )

        return records

    def _format_api_label(self, api_node: Any) -> str:
        """Create a concise label for an API node."""
        app_name = self._clean_text(api_node.attributes.get("app_name"))
        api_name = self._clean_text(api_node.attributes.get("api_name"))

        if app_name and api_name:
            return f"{app_name}.{api_name}"
        if api_name:
            return api_name
        if app_name:
            return app_name
        return f"api_{api_node.node_id}"

    def _clean_text(self, value: Optional[str]) -> str:
        """Strip whitespace and normalise placeholder text."""
        if value is None:
            return ""
        return value.strip()

    def _get_api_labels(self, api_indices: List[int]) -> List[str]:
        """Return human-readable labels for a list of API indices."""
        labels: List[str] = []
        for api_idx in api_indices:
            api_node = self.graph.get_node("api", api_idx)
            if api_node is None:
                continue
            label = self._format_api_label(api_node)
            if label:
                labels.append(label)
        return labels

    def _get_primary_app_name(self, api_indices: List[int]) -> Optional[str]:
        """Return the first available app name for associated APIs."""
        for api_idx in api_indices:
            api_node = self.graph.get_node("api", api_idx)
            if api_node is None:
                continue
            app_name = self._clean_text(api_node.attributes.get("app_name"))
            if app_name:
                return app_name
        return None
