"""
AppWorld-specific graph loader for building heterogeneous graphs from API documentation.
"""

import json
import os
import pickle
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Set
from collections import defaultdict
from HetreoGraph import HeteroGraph


class AppWorldGraphLoader:
    """
    Specific loader for AppWorld API documentation.
    Creates a heterogeneous graph with API, Parameter, and State nodes.
    
    Graph Structure:
    - API nodes: API endpoints
    - Parameter nodes: Input parameters and output (success response) parameters
    - State nodes: Response states (success/failure)
    
    Edge Structure:
    - API -> Parameter (has_input_param): Links API to input parameters
    - API -> State (returns_state): Links API to response states
    - API -> Parameter (has_output_param): Links API to output parameters (from success response)
    """
    
    def __init__(self, graph: Optional[HeteroGraph] = None):
        self.graph = graph if graph is not None else HeteroGraph()
        
        # Register node types with schemas
        self.graph.add_node_type('api', [
            'app_name', 'api_name', 'path', 'method', 'description'
        ])
        self.graph.add_node_type('parameter', [
            'name', 'type', 'required', 'description', 'default', 'constraints',
            'source'  # 'input' or 'output'
        ])
        self.graph.add_node_type('state', [
            'description', 'is_success_status'
        ])
    
    def _normalize_type(self, type_value: Any) -> str:
        """Normalize all types to either 'boolean' or 'text'."""
        if isinstance(type_value, str):
            type_lower = type_value.lower()
            if type_lower in ['boolean', 'bool']:
                return 'boolean'
        elif isinstance(type_value, bool):
            return 'boolean'
        return 'text'
    
    def _infer_type_from_value(self, value: Any) -> str:
        """Infer normalized type from a value."""
        if isinstance(value, bool):
            return 'boolean'
        return 'text'
    
    def _parse_response_schema_to_parameters(self, response_schema: Any, 
                                            api_idx: int, 
                                            prefix: str = "") -> List[int]:
        """
        Convert success response schema into parameter nodes.
        Each parameter is unique (no deduplication).
        Links parameters directly to the API node.
        Flattens nested objects by combining keys with underscores.
        
        Args:
            response_schema: The success response schema to parse
            api_idx: The API node index to link parameters to
            prefix: Prefix for nested object keys (e.g., "sender_")
            
        Returns:
            List of parameter node indices
            
        Example:
            {"sender": {"name": "string", "email": "..."}} 
            becomes:
            - sender_name (text)
            - sender_email (text)
        """
        param_indices = []
        
        # Handle list responses (array of objects)
        if isinstance(response_schema, list):
            if len(response_schema) > 0:
                # Take the first element as the schema template
                if isinstance(response_schema[0], dict):
                    # Recursively parse the object in the array
                    param_indices.extend(
                        self._parse_response_schema_to_parameters(
                            response_schema[0], api_idx, prefix
                        )
                    )
                else:
                    # Array of primitives
                    param_type = self._infer_type_from_value(response_schema[0])
                    param_name = f"{prefix}array_item" if prefix else "array_item"
                    param_idx = self.graph.add_node('parameter', {
                        'name': param_name,
                        'type': param_type,
                        'required': True,
                        'description': '',
                        'default': None,
                        'constraints': [],
                        'source': 'output'
                    })
                    param_indices.append(param_idx)
                    # Link parameter directly to API
                    self.graph.add_edge('api', 'has_output_param', 'parameter',
                                      api_idx, param_idx)
            return param_indices
        
        # Handle dict responses (object)
        if not isinstance(response_schema, dict):
            return param_indices
        
        for param_name, param_value in response_schema.items():
            # Create full name with prefix (e.g., "sender_name")
            full_name = f"{prefix}{param_name}"
            
            # Infer and normalize type
            param_type = self._infer_type_from_value(param_value)
            
            # Handle nested objects recursively with new prefix
            if isinstance(param_value, dict):
                # Recursively parse with prefix (e.g., "sender_")
                nested_params = self._parse_response_schema_to_parameters(
                    param_value, api_idx, prefix=f"{full_name}_"
                )
                param_indices.extend(nested_params)
                continue
            
            # Create parameter node (no deduplication - each is unique)
            param_idx = self.graph.add_node('parameter', {
                'name': full_name,
                'type': param_type,
                'required': True,
                'description': '',
                'default': None,
                'constraints': [],
                'source': 'output'
            })
            param_indices.append(param_idx)
            
            # Link parameter directly to API (not through state)
            self.graph.add_edge('api', 'has_output_param', 'parameter',
                              api_idx, param_idx)
        
        return param_indices
    
    def add_api_from_standard_format(self, api_data: Dict[str, Any]) -> int:
        """
        Add an API and its associated parameters/states from standard format JSON.
        Returns the index of the created API node.
        No deduplication - each node is unique.
        """
        # Create API node
        api_idx = self.graph.add_node('api', {
            'app_name': api_data['app_name'],
            'api_name': api_data['api_name'],
            'path': api_data['path'],
            'method': api_data['method'],
            'description': api_data['description']
        })
        
        # Add input parameters (each is unique)
        for param_data in api_data.get('parameters', []):
            # Normalize type to boolean or text
            param_type = self._normalize_type(param_data['type'])
            
            param_idx = self.graph.add_node('parameter', {
                'name': param_data['name'],
                'type': param_type,
                'required': param_data['required'],
                'description': param_data.get('description', ''),
                'default': param_data.get('default'),
                'constraints': param_data.get('constraints', []),
                'source': 'input'
            })
            
            # Create edge from API to input parameter
            self.graph.add_edge('api', 'has_input_param', 'parameter',
                              api_idx, param_idx)
        
        # Add response states (no deduplication)
        response_schemas = api_data.get('response_schemas', {})
        
        # Process success response
        if 'success' in response_schemas:
            success_state_idx = self.graph.add_node('state', {
                'description': 'success',
                'is_success_status': True
            })
            self.graph.add_edge('api', 'returns_state', 'state',
                              api_idx, success_state_idx)
            
            # Convert success response to parameters (linked directly to API)
            self._parse_response_schema_to_parameters(
                response_schemas['success'], api_idx
            )
        
        # Process failure response (no output parameters needed)
        if 'failure' in response_schemas:
            failure_state_idx = self.graph.add_node('state', {
                'description': 'failure',
                'is_success_status': False
            })
            self.graph.add_edge('api', 'returns_state', 'state',
                              api_idx, failure_state_idx)
        
        return api_idx
    
    def load_from_json_file(self, json_path: str):
        """Load API documentation from a standard format JSON file."""
        with open(json_path, 'r', encoding='utf-8') as f:
            api_docs = json.load(f)
        
        # Each top-level key is an API
        for api_name, api_data in api_docs.items():
            self.add_api_from_standard_format(api_data)
    
    def get_api_details(self, api_idx: int) -> Optional[Dict[str, Any]]:
        """Get details of a specific API node."""
        api_node = self.graph.get_node('api', api_idx)
        if api_node is None:
            return None
        
        # Find input parameters
        input_params = []
        edge_key = ('api', 'has_input_param', 'parameter')
        if edge_key in self.graph.edges:
            for src, dst in self.graph.edges[edge_key]:
                if src == api_idx:
                    param_node = self.graph.get_node('parameter', dst)
                    if param_node:
                        input_params.append(param_node.to_dict())
        
        # Find output parameters (from success response)
        output_params = []
        edge_key = ('api', 'has_output_param', 'parameter')
        if edge_key in self.graph.edges:
            for src, dst in self.graph.edges[edge_key]:
                if src == api_idx:
                    param_node = self.graph.get_node('parameter', dst)
                    if param_node:
                        output_params.append(param_node.to_dict())
        
        # Find states
        states = []
        edge_key = ('api', 'returns_state', 'state')
        if edge_key in self.graph.edges:
            for src, dst in self.graph.edges[edge_key]:
                if src == api_idx:
                    state_node = self.graph.get_node('state', dst)
                    if state_node:
                        states.append(state_node.to_dict())
        
        return {
            'api': api_node.to_dict(),
            'input_parameters': input_params,
            'output_parameters': output_params,
            'states': states
        }


class APITrajectoryLoader:
    """
    Loader for API trajectories from agent execution logs.
    Builds API dependency graphs from successful task executions.
    
    Features:
    - Load API call sequences from JSONL logs
    - Filter by successful tasks only
    - Build API dependency edges with frequency tracking
    - Support for graph persistence (save/load)
    """
    
    def __init__(self, graph: Optional[HeteroGraph] = None):
        """
        Initialize the trajectory loader.
        
        Args:
            graph: Optional existing HeteroGraph. If None, creates a new one.
        """
        self.graph = graph if graph is not None else HeteroGraph()
        
        # Register edge type for API dependencies
        if ('api', 'followed_by', 'api') not in self.graph.edges:
            self.graph.edges[('api', 'followed_by', 'api')] = []
        
        # Track edge frequencies: (src_idx, dst_idx) -> count
        self.edge_frequencies: Dict[Tuple[int, int], int] = defaultdict(int)
        
        # Cache for API node lookup: (app_name, api_name) -> node_idx
        self._api_lookup_cache: Optional[Dict[Tuple[str, str], int]] = None
    
    def _parse_url_to_api_name(self, url: str) -> Optional[Tuple[str, str]]:
        """
        Parse URL to extract app_name and api_name.
        
        Examples:
            /venmo/auth/token -> (venmo, login)
            /venmo/social_feed -> (venmo, show_social_feed)
            /supervisor/account_passwords -> (supervisor, show_account_passwords)
        
        Args:
            url: The API endpoint URL
            
        Returns:
            Tuple of (app_name, api_name) or None if URL is not a valid API call
        """
        # Skip API documentation endpoints
        if url.startswith('/api_docs/'):
            return None
        
        # Parse URL pattern: /app_name/endpoint
        parts = url.strip('/').split('/')
        if len(parts) < 2:
            return None
        
        app_name = parts[0]
        endpoint = '_'.join(parts[1:])  # Join remaining parts with underscore
        
        # Common endpoint patterns and their API names
        # This is a heuristic mapping - may need refinement based on actual API docs
        return (app_name, endpoint)
    
    def _build_api_lookup_cache(self):
        """Build a lookup cache for fast API node retrieval."""
        if self._api_lookup_cache is not None:
            return
        
        self._api_lookup_cache = {}
        
        if 'api' not in self.graph.nodes:
            return
        
        for idx, node in enumerate(self.graph.nodes['api']):
            app_name = node.attributes.get('app_name')
            api_name = node.attributes.get('api_name')
            if app_name and api_name:
                self._api_lookup_cache[(app_name, api_name)] = idx
    
    def _find_api_node(self, app_name: str, api_name: str) -> Optional[int]:
        """
        Find API node index by app_name and api_name.
        
        Args:
            app_name: The application name (e.g., 'venmo')
            api_name: The API name (e.g., 'login')
            
        Returns:
            Node index if found, None otherwise
        """
        self._build_api_lookup_cache()
        return self._api_lookup_cache.get((app_name, api_name))
    
    def _match_url_to_api_node(self, url: str, method: str) -> Optional[int]:
        """
        Match a URL and method to an API node in the graph.
        
        This uses heuristics to match URLs to API names since the URL structure
        may not exactly match the API names in the documentation.
        
        Args:
            url: The API endpoint URL
            method: HTTP method (GET, POST, etc.)
            
        Returns:
            Node index if found, None otherwise
        """
        parsed = self._parse_url_to_api_name(url)
        if parsed is None:
            return None
        
        app_name, endpoint = parsed
        
        # Try direct match first
        node_idx = self._find_api_node(app_name, endpoint)
        if node_idx is not None:
            return node_idx
        
        # Try common variations
        # Example: auth/token might be 'login', social_feed might be 'show_social_feed'
        variations = [
            endpoint,
            f"show_{endpoint}",
            f"get_{endpoint}",
            f"list_{endpoint}",
        ]
        
        # For POST/PUT/DELETE, try action prefixes
        if method.upper() in ['POST', 'PUT', 'PATCH']:
            variations.extend([
                f"create_{endpoint}",
                f"update_{endpoint}",
                f"add_{endpoint}",
            ])
        elif method.upper() == 'DELETE':
            variations.append(f"delete_{endpoint}")
        
        for variation in variations:
            node_idx = self._find_api_node(app_name, variation)
            if node_idx is not None:
                return node_idx
        
        # If still not found, try fuzzy matching on all API nodes
        if 'api' in self.graph.nodes:
            for idx, node in enumerate(self.graph.nodes['api']):
                if node.attributes.get('app_name') == app_name:
                    node_api_name = node.attributes.get('api_name', '')
                    node_path = node.attributes.get('path', '')
                    
                    # Check if URL matches the path
                    if url in node_path or node_path in url:
                        return idx
                    
                    # Check if endpoint is in api_name
                    if endpoint in node_api_name or node_api_name in endpoint:
                        return idx
        
        return None
    
    def is_task_successful(self, task_path: str) -> bool:
        """
        Check if a task is successful by reading the evaluation report.
        
        Args:
            task_path: Path to the task directory
            
        Returns:
            True if task has 0 failed tests, False otherwise
        """
        report_path = os.path.join(task_path, 'evaluation', 'report.md')
        
        if not os.path.exists(report_path):
            return False
        
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Look for "Num Failed Tests : 0"
            match = re.search(r'Num Failed Tests\s*:\s*(\d+)', content)
            if match:
                failed_tests = int(match.group(1))
                return failed_tests == 0
            
            return False
        except Exception as e:
            print(f"Error reading report at {report_path}: {e}")
            return False
    
    def load_trajectory_from_file(self, api_calls_path: str) -> List[Tuple[str, str]]:
        """
        Load API call sequence from a JSONL file.
        
        Args:
            api_calls_path: Path to the api_calls.jsonl file
            
        Returns:
            List of (url, method) tuples representing the API call sequence
        """
        trajectory = []
        
        if not os.path.exists(api_calls_path):
            return trajectory
        
        try:
            with open(api_calls_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        call = json.loads(line)
                        url = call.get('url', '')
                        method = call.get('method', 'GET')
                        
                        # Skip API documentation calls
                        if not url.startswith('/api_docs/'):
                            trajectory.append((url, method))
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            print(f"Error reading API calls from {api_calls_path}: {e}")
        
        return trajectory
    
    def add_trajectory_to_graph(self, trajectory: List[Tuple[str, str]]):
        """
        Add API dependencies from a trajectory to the graph.
        
        Creates 'followed_by' edges between consecutive API calls.
        Tracks edge frequencies for multiple occurrences.
        
        Args:
            trajectory: List of (url, method) tuples
        """
        if len(trajectory) < 2:
            return
        
        # Convert trajectory to API node indices
        api_indices = []
        for url, method in trajectory:
            node_idx = self._match_url_to_api_node(url, method)
            if node_idx is not None:
                api_indices.append(node_idx)
        
        # Create edges between consecutive APIs
        for i in range(len(api_indices) - 1):
            src_idx = api_indices[i]
            dst_idx = api_indices[i + 1]
            
            # Update frequency
            edge_key = (src_idx, dst_idx)
            self.edge_frequencies[edge_key] += 1
            
            # Add edge if not already present
            edge_list = self.graph.edges[('api', 'followed_by', 'api')]
            if (src_idx, dst_idx) not in edge_list:
                self.graph.add_edge('api', 'followed_by', 'api', src_idx, dst_idx)
    
    def load_trajectories_from_tasks(self, tasks_base_path: str, 
                                     success_only: bool = True) -> Dict[str, Any]:
        """
        Load trajectories from multiple task directories.
        
        Args:
            tasks_base_path: Base path containing task directories
            success_only: If True, only load trajectories from successful tasks
            
        Returns:
            Dictionary with statistics about loaded trajectories
        """
        stats = {
            'total_tasks': 0,
            'successful_tasks': 0,
            'failed_tasks': 0,
            'trajectories_loaded': 0,
            'total_api_calls': 0,
            'unique_edges': 0,
        }
        
        if not os.path.exists(tasks_base_path):
            print(f"Tasks path does not exist: {tasks_base_path}")
            return stats
        
        # Iterate through all task directories
        for task_dir in os.listdir(tasks_base_path):
            task_path = os.path.join(tasks_base_path, task_dir)
            
            if not os.path.isdir(task_path):
                continue
            
            stats['total_tasks'] += 1
            
            # Check if task is successful
            is_successful = self.is_task_successful(task_path)
            
            if is_successful:
                stats['successful_tasks'] += 1
            else:
                stats['failed_tasks'] += 1
                if success_only:
                    continue
            
            # Load trajectory
            api_calls_path = os.path.join(task_path, 'logs', 'api_calls.jsonl')
            trajectory = self.load_trajectory_from_file(api_calls_path)
            
            if trajectory:
                stats['trajectories_loaded'] += 1
                stats['total_api_calls'] += len(trajectory)
                self.add_trajectory_to_graph(trajectory)
        
        # Update unique edges count
        stats['unique_edges'] = len(self.edge_frequencies)
        
        return stats
    
    def get_edge_frequency(self, src_idx: int, dst_idx: int) -> int:
        """
        Get the frequency of an edge between two API nodes.
        
        Args:
            src_idx: Source API node index
            dst_idx: Destination API node index
            
        Returns:
            Number of times this edge appears in trajectories
        """
        return self.edge_frequencies.get((src_idx, dst_idx), 0)
    
    def get_api_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about API dependencies in the graph.
        
        Returns:
            Dictionary with various statistics
        """
        stats = {
            'total_api_nodes': len(self.graph.nodes.get('api', [])),
            'total_dependency_edges': len(self.graph.edges.get(('api', 'followed_by', 'api'), [])),
            'unique_edges': len(self.edge_frequencies),
            'total_edge_occurrences': sum(self.edge_frequencies.values()),
            'most_common_edges': [],
        }
        
        # Find most common edges
        if self.edge_frequencies:
            sorted_edges = sorted(
                self.edge_frequencies.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]  # Top 10
            
            for (src_idx, dst_idx), freq in sorted_edges:
                src_node = self.graph.get_node('api', src_idx)
                dst_node = self.graph.get_node('api', dst_idx)
                
                if src_node and dst_node:
                    stats['most_common_edges'].append({
                        'from': f"{src_node.attributes.get('app_name')}.{src_node.attributes.get('api_name')}",
                        'to': f"{dst_node.attributes.get('app_name')}.{dst_node.attributes.get('api_name')}",
                        'frequency': freq
                    })
        
        return stats
    
    def extract_api_parameters(self, trajectory: List[Tuple[str, str]], 
                               api_calls_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract parameters from API calls in a trajectory.
        
        This is a helper function for future use when parameter analysis is needed.
        
        Args:
            trajectory: List of (url, method) tuples
            api_calls_data: List of full API call data with parameters
            
        Returns:
            List of dictionaries containing API call info with parameters
        """
        result = []
        
        for i, (url, method) in enumerate(trajectory):
            if i < len(api_calls_data):
                call_data = api_calls_data[i]
                node_idx = self._match_url_to_api_node(url, method)
                
                if node_idx is not None:
                    result.append({
                        'api_node_idx': node_idx,
                        'url': url,
                        'method': method,
                        'parameters': call_data.get('data', {}),
                    })
        
        return result
    
    @staticmethod
    def build_complete_graph_from_api_docs(api_docs_dir: str, 
                                           cache_path: Optional[str] = None) -> HeteroGraph:
        """
        Build a complete HeteroGraph from all API documentation files.
        
        This loads all API definitions from the standard format JSON files
        and creates a comprehensive graph with all APIs, parameters, and states.
        
        Args:
            api_docs_dir: Directory containing API documentation JSON files
            cache_path: Optional path to save/load cached graph
            
        Returns:
            HeteroGraph with all APIs loaded
        """
        # Try to load from cache first
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    graph = pickle.load(f)
                print(f"Loaded graph from cache: {cache_path}")
                return graph
            except Exception as e:
                print(f"Error loading cached graph: {e}")
        
        # Build graph from scratch
        graph = HeteroGraph()
        loader = AppWorldGraphLoader(graph)
        
        # Load all JSON files in the directory
        if not os.path.exists(api_docs_dir):
            print(f"API docs directory does not exist: {api_docs_dir}")
            return graph
        
        json_files = list(Path(api_docs_dir).glob('*.json'))
        
        for json_file in json_files:
            try:
                loader.load_from_json_file(str(json_file))
                print(f"Loaded APIs from: {json_file.name}")
            except Exception as e:
                print(f"Error loading {json_file.name}: {e}")
        
        # Save to cache if path provided
        if cache_path:
            try:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                with open(cache_path, 'wb') as f:
                    pickle.dump(graph, f)
                print(f"Saved graph to cache: {cache_path}")
            except Exception as e:
                print(f"Error saving graph to cache: {e}")
        
        return graph
    
    @staticmethod
    def save_graph(graph: HeteroGraph, save_path: str):
        """
        Save a HeteroGraph to disk.
        
        Args:
            graph: The graph to save
            save_path: Path to save the graph
        """
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump(graph, f)
            print(f"Graph saved to: {save_path}")
        except Exception as e:
            print(f"Error saving graph: {e}")
    
    @staticmethod
    def load_graph(load_path: str) -> Optional[HeteroGraph]:
        """
        Load a HeteroGraph from disk.
        
        Args:
            load_path: Path to load the graph from
            
        Returns:
            Loaded HeteroGraph or None if loading fails
        """
        try:
            with open(load_path, 'rb') as f:
                graph = pickle.load(f)
            print(f"Graph loaded from: {load_path}")
            return graph
        except Exception as e:
            print(f"Error loading graph: {e}")
            return None

