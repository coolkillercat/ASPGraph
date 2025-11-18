"""
State Builder for refining state nodes in HeteroGraph using LLM and trajectory analysis.

This module refines success state nodes for non-GET APIs using GPT-4o and builds
state node relationships from task trajectories.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

try:
    from openai import OpenAI
except ImportError:
    print("Warning: openai package not found. Install it with: pip install openai")
    OpenAI = None

try:
    from pydantic import BaseModel, Field
except ImportError:
    print("Warning: pydantic package not found. Install it with: pip install pydantic")
    BaseModel = None
    Field = None

from HetreoGraph import HeteroGraph
from appworld_loader import AppWorldGraphLoader, APITrajectoryLoader


class StateRefinementResponse(BaseModel):
    """Pydantic model for structured state refinement response."""
    state_name: str = Field(
        description="A concise state node name (e.g., 'placed_order', 'account_created', 'item_added_to_cart')"
    )
    description: str = Field(
        description="A short description of the state (e.g., 'An order is placed for the items in the cart.')"
    )
    related_parameters: List[str] = Field(
        default_factory=list,
        description="A list of parameter names from the success response that are related to this state (e.g., ['order_id'])"
    )

# Get the directory where this file is located
_STATE_BUILDER_DIR = Path(__file__).parent
_PROMPT_TEMPLATE_PATH = _STATE_BUILDER_DIR / "prompts" / "state_refinement_prompt.txt"


class StateBuilder:
    """
    Builder for refining state nodes in a HeteroGraph.
    
    Features:
    - Refines success state nodes for non-GET APIs using GPT-4o
    - Processes task trajectories to build state node relationships
    - Tracks edge frequencies between state nodes
    """
    
    def __init__(self, graph: HeteroGraph, openai_api_key: Optional[str] = None):
        """
        Initialize the StateBuilder.
        
        Args:
            graph: The HeteroGraph containing API and state nodes
            openai_api_key: Optional OpenAI API key. If None, uses OPENAI_API_KEY env var.
        """
        self.graph = graph
        
        # Initialize OpenAI client
        if OpenAI is None:
            raise ImportError("openai package is required. Install with: pip install openai")
        
        api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY env var or pass openai_api_key parameter.")
        
        self.client = OpenAI(api_key=api_key)
        
        # Track state node edge frequencies: (src_idx, dst_idx) -> count
        self.state_edge_frequencies: Dict[Tuple[int, int], int] = defaultdict(int)
        
        # Cache for API to state node mapping: api_idx -> success_state_idx
        self._api_to_success_state_cache: Dict[int, int] = {}
        
        # Load prompt template
        self._prompt_template = self._load_prompt_template()
    
    def _load_prompt_template(self) -> str:
        """
        Load the prompt template from file.
        
        Returns:
            Prompt template string
        """
        try:
            with open(_PROMPT_TEMPLATE_PATH, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            print(f"Warning: Prompt template not found at {_PROMPT_TEMPLATE_PATH}")
            print("Using default prompt template.")
            return """You are analyzing an API endpoint to determine what state change occurs when it executes successfully.

API Information:
- API Name: {api_name}
- Method: {method}
- Description: {api_description}
{input_params_str}{output_params_str}
- Success Response Structure: {success_response_json}

Based on this information, predict what state will change in the environment if this API executes successfully.

Please provide:
1. A concise state node name (e.g., "placed_order", "account_created", "item_added_to_cart")
2. A short description of the state (e.g., "An order is placed for the items in the cart.")
3. A list of parameter names from the success response that are related to this state (e.g., ["order_id"])

Respond in JSON format:
{{
    "state_name": "...",
    "description": "...",
    "related_parameters": ["param1", "param2", ...]
}}"""
    
    def _get_api_success_state(self, api_idx: int) -> Optional[int]:
        """
        Get the success state node index for an API.
        
        Args:
            api_idx: The API node index
            
        Returns:
            Success state node index if found, None otherwise
        """
        if api_idx in self._api_to_success_state_cache:
            return self._api_to_success_state_cache[api_idx]
        
        edge_key = ('api', 'returns_state', 'state')
        if edge_key not in self.graph.edges:
            return None
        
        for src, dst in self.graph.edges[edge_key]:
            if src == api_idx:
                state_node = self.graph.get_node('state', dst)
                if state_node and state_node.attributes.get('is_success_status', False):
                    self._api_to_success_state_cache[api_idx] = dst
                    return dst
        
        return None
    
    def _get_api_details_with_response(self, api_idx: int) -> Optional[Dict[str, Any]]:
        """
        Get API details including success response schema.
        
        Args:
            api_idx: The API node index
            
        Returns:
            Dictionary with API details and success response, or None
        """
        api_node = self.graph.get_node('api', api_idx)
        if api_node is None:
            return None
        
        # Get API details using AppWorldGraphLoader method
        loader = AppWorldGraphLoader(self.graph)
        api_details = loader.get_api_details(api_idx)
        
        if api_details is None:
            return None
        
        # Reconstruct success response schema from output parameters
        # Handle nested parameters (e.g., "sender_name" -> {"sender": {"name": ...}})
        success_response = {}
        for param in api_details.get('output_parameters', []):
            param_name = param.get('name', '')
            param_type = param.get('type', 'text')
            
            # Determine path separators (supports legacy '_' and new '->')
            if '->' in param_name:
                parts = param_name.split('->')
            elif '_' in param_name:
                parts = param_name.split('_')
            else:
                parts = [param_name]
            
            current = success_response
            for part in parts[:-1]:
                if part not in current or not isinstance(current[part], dict):
                    current[part] = {}
                current = current[part]
            current[parts[-1]] = f"<{param_type}>"
        
        return {
            'api': api_details['api'],
            'description': api_details['api'].get('description', ''),
            'method': api_details['api'].get('method', ''),
            'input_parameters': api_details['input_parameters'],
            'output_parameters': api_details['output_parameters'],
            'success_response': success_response
        }
    
    def _call_gpt4o_for_state_refinement(self, api_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Call GPT-4o to refine success state node using Pydantic structured output.
        
        Args:
            api_info: Dictionary containing API information, description, and success response
            
        Returns:
            Dictionary with state_name, description, and related_parameters
        """
        if BaseModel is None:
            raise ImportError("pydantic package is required. Install with: pip install pydantic")
        
        api_name = api_info['api'].get('api_name', '')
        api_description = api_info.get('description', '')
        method = api_info.get('method', '')
        success_response = api_info.get('success_response', {})
        
        # Format input parameters for context
        input_params_str = ""
        if api_info.get('input_parameters'):
            input_params_str = "\n- Input Parameters:\n"
            for param in api_info['input_parameters']:
                param_name = param.get('name', '')
                param_desc = param.get('description', '')
                input_params_str += f"  - {param_name}: {param_desc}\n"
        
        # Format output parameters for context
        output_params_str = ""
        if api_info.get('output_parameters'):
            output_params_str = "\n- Output Parameters (from success response):\n"
            for param in api_info['output_parameters']:
                param_name = param.get('name', '')
                param_type = param.get('type', 'text')
                output_params_str += f"  - {param_name} ({param_type})\n"
        
        # Format the prompt template
        prompt = self._prompt_template.format(
            api_name=api_name,
            method=method,
            api_description=api_description,
            input_params_str=input_params_str,
            output_params_str=output_params_str,
            success_response_json=json.dumps(success_response, indent=2)
        )

        try:
            # Use structured output with Pydantic model
            response = self.client.beta.chat.completions.parse(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are an expert at analyzing API endpoints and predicting state changes."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                response_format=StateRefinementResponse
            )
            
            # Extract the parsed response
            message = response.choices[0].message
            
            # Check if model refused to generate output
            if message.refusal:
                print(f"Warning: Model refused to generate output for API {api_name}: {message.refusal}")
                # Return default values
                return {
                    "state_name": "success",
                    "description": "API executed successfully",
                    "related_parameters": []
                }
            
            # Get parsed response
            if message.parsed:
                parsed_response = message.parsed
                # Convert Pydantic model to dictionary
                return {
                    "state_name": parsed_response.state_name,
                    "description": parsed_response.description,
                    "related_parameters": parsed_response.related_parameters
                }
            else:
                # Fallback if parsed is None
                print(f"Warning: No parsed response for API {api_name}")
                return {
                    "state_name": "success",
                    "description": "API executed successfully",
                    "related_parameters": []
                }
            
        except AttributeError:
            # Fallback for older OpenAI client versions that don't support .parse()
            # Try using response_format with JSON schema
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": "You are an expert at analyzing API endpoints and predicting state changes."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                    response_format={"type": "json_object"}
                )
                
                result = json.loads(response.choices[0].message.content)
                # Validate with Pydantic model
                validated = StateRefinementResponse(**result)
                return {
                    "state_name": validated.state_name,
                    "description": validated.description,
                    "related_parameters": validated.related_parameters
                }
            except Exception as e:
                print(f"Error calling GPT-4o for API {api_name}: {e}")
                # Return default values
                return {
                    "state_name": "success",
                    "description": "API executed successfully",
                    "related_parameters": []
                }
        except Exception as e:
            print(f"Error calling GPT-4o for API {api_name}: {e}")
            # Return default values
            return {
                "state_name": "success",
                "description": "API executed successfully",
                "related_parameters": []
            }
    
    def refine_success_states_for_non_get_apis(self):
        """
        Refine success state nodes for all non-GET APIs using GPT-4o.
        
        Updates the state node attributes with refined name, description, and links
        related parameters to the state.
        """
        if 'api' not in self.graph.nodes:
            return
        
        print("Refining success states for non-GET APIs...")
        refined_count = 0
        
        for api_idx, api_node in enumerate(self.graph.nodes['api']):
            method = api_node.attributes.get('method', '').upper()
            
            # Skip GET methods
            if method == 'GET':
                continue
            
            # Get success state node
            success_state_idx = self._get_api_success_state(api_idx)
            if success_state_idx is None:
                continue
            
            # Get API details with response
            api_info = self._get_api_details_with_response(api_idx)
            if api_info is None:
                continue
            
            # Call GPT-4o to refine state
            api_name = api_node.attributes.get('api_name', '')
            print(f"  Refining state for API: {api_name}")
            
            refinement = self._call_gpt4o_for_state_refinement(api_info)
            
            # Update state node attributes
            state_node = self.graph.get_node('state', success_state_idx)
            if state_node:
                state_node.attributes['state_name'] = refinement.get('state_name', 'success')
                state_node.attributes['description'] = refinement.get('description', 'success')
                state_node.attributes['related_parameters'] = refinement.get('related_parameters', [])
                refined_count += 1
        
        print(f"Refined {refined_count} success state nodes.")
    
    def _match_api_to_node(self, url: str, method: str) -> Optional[int]:
        """
        Match a URL and method to an API node index.
        Uses similar logic to APITrajectoryLoader.
        
        Args:
            url: The API endpoint URL
            method: HTTP method
            
        Returns:
            API node index if found, None otherwise
        """
        # Skip API documentation endpoints
        if url.startswith('/api_docs/'):
            return None
        
        # Parse URL pattern: /app_name/endpoint
        parts = url.strip('/').split('/')
        if len(parts) < 2:
            return None
        
        app_name = parts[0]
        endpoint = '_'.join(parts[1:])
        
        # Try to find matching API node
        if 'api' not in self.graph.nodes:
            return None
        
        for idx, node in enumerate(self.graph.nodes['api']):
            node_app_name = node.attributes.get('app_name', '')
            node_api_name = node.attributes.get('api_name', '')
            node_path = node.attributes.get('path', '')
            node_method = node.attributes.get('method', '').upper()
            
            # Check if app name and method match
            if node_app_name != app_name or node_method != method.upper():
                continue
            
            # Try direct match
            if endpoint == node_api_name:
                return idx
            
            # Try path match
            if url == node_path or url in node_path or node_path in url:
                return idx
            
            # Try variations
            variations = [
                endpoint,
                f"show_{endpoint}",
                f"get_{endpoint}",
                f"list_{endpoint}",
            ]
            
            if method.upper() in ['POST', 'PUT', 'PATCH']:
                variations.extend([
                    f"create_{endpoint}",
                    f"update_{endpoint}",
                    f"add_{endpoint}",
                ])
            elif method.upper() == 'DELETE':
                variations.append(f"delete_{endpoint}")
            
            if node_api_name in variations:
                return idx
        
        return None
    
    def _get_state_nodes_from_trajectory(self, trajectory: List[Tuple[str, str]]) -> List[int]:
        """
        Extract state node indices from a trajectory of API calls.
        Only includes non-GET methods and their corresponding success states.
        
        Args:
            trajectory: List of (url, method) tuples
            
        Returns:
            List of state node indices in order
        """
        state_indices = []
        
        for url, method in trajectory:
            # Only process non-GET methods
            if method.upper() == 'GET':
                continue
            
            # Find API node
            api_idx = self._match_api_to_node(url, method)
            if api_idx is None:
                continue
            
            # Get success state node
            success_state_idx = self._get_api_success_state(api_idx)
            if success_state_idx is not None:
                state_indices.append(success_state_idx)
        
        return state_indices
    
    def _add_state_edges_from_sequence(self, state_sequence: List[int]):
        """
        Add edges between state nodes based on their order in a sequence.
        
        For sequence A->B->C->D, adds edges: A->B, A->C, A->D, B->C, B->D, C->D
        This reflects historical relationships between states.
        
        Args:
            state_sequence: List of state node indices in order
        """
        if len(state_sequence) < 2:
            return
        
        # Add edges: each state connects to all states that come after it
        for i in range(len(state_sequence)):
            src_state_idx = state_sequence[i]
            for j in range(i + 1, len(state_sequence)):
                dst_state_idx = state_sequence[j]
                
                # Update frequency
                edge_key = (src_state_idx, dst_state_idx)
                self.state_edge_frequencies[edge_key] += 1
                
                # Add edge if not already present
                edge_type = ('state', 'precedes', 'state')
                if edge_type not in self.graph.edges:
                    self.graph.edges[edge_type] = []
                
                if (src_state_idx, dst_state_idx) not in self.graph.edges[edge_type]:
                    self.graph.add_edge('state', 'precedes', 'state', 
                                      src_state_idx, dst_state_idx)
    
    def process_trajectory(self, trajectory: List[Tuple[str, str]]):
        """
        Process a single trajectory to build state node relationships.
        
        Args:
            trajectory: List of (url, method) tuples
        """
        state_sequence = self._get_state_nodes_from_trajectory(trajectory)
        if len(state_sequence) >= 2:
            self._add_state_edges_from_sequence(state_sequence)
    
    def load_trajectories_from_tasks(self, tasks_base_path: str, 
                                     success_only: bool = True):
        """
        Load trajectories from task directories and process them to build state relationships.
        
        Args:
            tasks_base_path: Base path containing task directories
            success_only: If True, only load trajectories from successful tasks
            
        Returns:
            Dictionary with statistics about processed trajectories
        """
        stats = {
            'total_tasks': 0,
            'successful_tasks': 0,
            'failed_tasks': 0,
            'trajectories_processed': 0,
            'total_state_edges': 0,
            'unique_state_edges': 0,
        }
        
        if not os.path.exists(tasks_base_path):
            print(f"Tasks path does not exist: {tasks_base_path}")
            return stats
        
        # Use APITrajectoryLoader to check task success and load trajectories
        trajectory_loader = APITrajectoryLoader(self.graph)
        
        # Iterate through all task directories
        for task_dir in os.listdir(tasks_base_path):
            task_path = os.path.join(tasks_base_path, task_dir)
            
            if not os.path.isdir(task_path):
                continue
            
            stats['total_tasks'] += 1
            
            # Check if task is successful
            is_successful = trajectory_loader.is_task_successful(task_path)
            
            if is_successful:
                stats['successful_tasks'] += 1
            else:
                stats['failed_tasks'] += 1
                if success_only:
                    continue
            
            # Load trajectory
            api_calls_path = os.path.join(task_path, 'logs', 'api_calls.jsonl')
            trajectory = trajectory_loader.load_trajectory_from_file(api_calls_path)
            
            if trajectory:
                stats['trajectories_processed'] += 1
                self.process_trajectory(trajectory)
        
        # Update statistics
        stats['total_state_edges'] = sum(self.state_edge_frequencies.values())
        stats['unique_state_edges'] = len(self.state_edge_frequencies)
        
        return stats
    
    def get_state_edge_frequency(self, src_state_idx: int, dst_state_idx: int) -> int:
        """
        Get the frequency of an edge between two state nodes.
        
        Args:
            src_state_idx: Source state node index
            dst_state_idx: Destination state node index
            
        Returns:
            Number of times this edge appears in trajectories
        """
        return self.state_edge_frequencies.get((src_state_idx, dst_state_idx), 0)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about state nodes and their relationships.
        
        Returns:
            Dictionary with various statistics
        """
        stats = {
            'total_state_nodes': len(self.graph.nodes.get('state', [])),
            'total_state_edges': len(self.graph.edges.get(('state', 'precedes', 'state'), [])),
            'unique_state_edges': len(self.state_edge_frequencies),
            'total_edge_occurrences': sum(self.state_edge_frequencies.values()),
            'most_common_state_edges': [],
        }
        
        # Find most common edges
        if self.state_edge_frequencies:
            sorted_edges = sorted(
                self.state_edge_frequencies.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]  # Top 10
            
            for (src_idx, dst_idx), freq in sorted_edges:
                src_node = self.graph.get_node('state', src_idx)
                dst_node = self.graph.get_node('state', dst_idx)
                
                if src_node and dst_node:
                    src_name = src_node.attributes.get('state_name', src_node.attributes.get('description', 'unknown'))
                    dst_name = dst_node.attributes.get('state_name', dst_node.attributes.get('description', 'unknown'))
                    stats['most_common_state_edges'].append({
                        'from': src_name,
                        'to': dst_name,
                        'frequency': freq
                    })
        
        return stats

