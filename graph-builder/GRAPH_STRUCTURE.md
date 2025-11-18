# Graph Structure Overview

The AppWorld heterogeneous graph unifies API definitions, request parameters, and execution states into a single structure that downstream tooling can refine and analyze.

## Node Types
- **API** – One node per endpoint in the standardized AppWorld documentation. Attributes capture `app_name`, `api_name`, `path`, `method`, and natural language descriptions.
- **Parameter** – Unique nodes for every input and success-response field. Output parameters inherit refined names and descriptions from `parameter_builder.py`, enabling semantic fingerprints for similarity search.
- **State** – Success and failure states emitted by APIs. Non-GET success states are enriched with GPT-derived labels, short descriptions, and related response parameters.

## Edge Types
- `api -> has_input_param -> parameter` links APIs to their request payload fields.
- `api -> has_output_param -> parameter` connects APIs to flattened success-response fields.
- `api -> returns_state -> state` captures the result states produced by each API call.
- `api -> followed_by -> api` records trajectory-derived API transitions with frequency metadata.
- `state -> precedes -> state` represents observed state-orderings reconstructed from successful task logs.

## Cached Artifacts
- **`graph-builder/cache/complete_graph.pkl`** – Base graph from API docs before semantic refinement.
- **`graph-builder/cache/refined_graph_with_states.pkl`** – Adds refined state nodes and trajectory edges.
- **`graph-builder/cache/refined_graph_with_states_and_params.pkl`** – Extends the graph with LLM-refined response parameters ready for semantic similarity computation in `S4.semantic_calculation.py`.

Together, these components power parameter-state embedding, edge scoring, and downstream exports to FalkorDB or CSV.

