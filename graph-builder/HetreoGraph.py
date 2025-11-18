import json
from typing import Dict, List, Any, Tuple, Optional
import torch
from torch_geometric.data import HeteroData
import csv
import os
from urllib.parse import urlparse, parse_qs


class GraphNode:
    """Base class for graph nodes with flexible attributes."""
    
    def __init__(self, node_id: int, node_type: str, attributes: Dict[str, Any]):
        self.node_id = node_id
        self.node_type = node_type
        self.attributes = attributes
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            **self.attributes
        }
    
    def get_feature_vector(self) -> List[float]:
        """Convert node attributes to a feature vector. Override in subclasses."""
        return [1.0]  # Default placeholder feature


class HeteroGraph:
    """
    A flexible heterogeneous graph framework that supports arbitrary node types
    and attributes. Each node type can have different attributes.
    """
    
    def __init__(self):
        self.data = HeteroData()
        
        # Storage: node_type -> list of nodes
        self.nodes: Dict[str, List[GraphNode]] = {}
        
        # Storage: (src_type, edge_type, dst_type) -> list of (src_idx, dst_idx)
        self.edges: Dict[Tuple[str, str, str], List[Tuple[int, int]]] = {}
        
        # Node type schemas (for documentation)
        self.node_schemas: Dict[str, List[str]] = {}
    
    def add_node_type(self, node_type: str, schema: Optional[List[str]] = None):
        """Register a new node type with optional schema."""
        if node_type not in self.nodes:
            self.nodes[node_type] = []
            self.node_schemas[node_type] = schema or []
    
    def add_node(self, node_type: str, attributes: Dict[str, Any]) -> int:
        """Add a node of specified type with given attributes. Returns node index."""
        if node_type not in self.nodes:
            self.add_node_type(node_type)
        
        node_id = len(self.nodes[node_type])
        node = GraphNode(node_id, node_type, attributes)
        self.nodes[node_type].append(node)
        return node_id
    
    def add_edge(self, src_type: str, edge_type: str, dst_type: str, 
                 src_idx: int, dst_idx: int):
        """Add an edge between two nodes."""
        edge_key = (src_type, edge_type, dst_type)
        if edge_key not in self.edges:
            self.edges[edge_key] = []
        self.edges[edge_key].append((src_idx, dst_idx))
    
    def remove_edge(self, src_type: str, edge_type: str, dst_type: str,
                    src_idx: Optional[int] = None, dst_idx: Optional[int] = None) -> int:
        """
        Remove edges of a given type optionally filtered by source/destination indices.
        
        Args:
            src_type: Source node type.
            edge_type: Edge relationship type.
            dst_type: Destination node type.
            src_idx: Optional source node index to match.
            dst_idx: Optional destination node index to match.
        
        Returns:
            Number of edges removed.
        """
        edge_key = (src_type, edge_type, dst_type)
        if edge_key not in self.edges:
            return 0
        
        removed = 0
        new_edges: List[Tuple[int, int]] = []
        for src, dst in self.edges[edge_key]:
            match_src = src_idx is None or src == src_idx
            match_dst = dst_idx is None or dst == dst_idx
            if match_src and match_dst:
                removed += 1
                continue
            new_edges.append((src, dst))
        
        self.edges[edge_key] = new_edges
        return removed
    
    def remove_node(self, node_type: str, node_idx: int) -> bool:
        """
        Remove a node and all edges referencing it. Reindexes remaining nodes of the same type.
        
        Args:
            node_type: Type of the node to remove.
            node_idx: Index of the node within its type list.
        
        Returns:
            True if the node was removed, False if the node does not exist.
        """
        if node_type not in self.nodes or not (0 <= node_idx < len(self.nodes[node_type])):
            return False
        
        # Remove edges that reference the node and adjust indices greater than node_idx
        for edge_key, edge_list in list(self.edges.items()):
            src_type, edge_type, dst_type = edge_key
            adjusted_edges: List[Tuple[int, int]] = []
            
            for src, dst in edge_list:
                if (src_type == node_type and src == node_idx) or \
                   (dst_type == node_type and dst == node_idx):
                    continue  # Drop edges directly connected to the node
                
                if src_type == node_type and src > node_idx:
                    src -= 1
                if dst_type == node_type and dst > node_idx:
                    dst -= 1
                
                adjusted_edges.append((src, dst))
            
            self.edges[edge_key] = adjusted_edges
        
        # Remove node and update subsequent node IDs
        self.nodes[node_type].pop(node_idx)
        for idx in range(node_idx, len(self.nodes[node_type])):
            node = self.nodes[node_type][idx]
            node.node_id = idx
        
        return True
    
    def build_pytorch_geometric_graph(self) -> HeteroData:
        """Build PyTorch Geometric HeteroData object from the collected nodes and edges."""
        data = HeteroData()
        
        # Add nodes for each type
        for node_type, node_list in self.nodes.items():
            if len(node_list) > 0:
                # Create feature vectors (can be customized)
                features = torch.ones((len(node_list), 1), dtype=torch.float)
                data[node_type].x = features
                data[node_type].num_nodes = len(node_list)
        
        # Add edges for each type
        for (src_type, edge_type, dst_type), edge_list in self.edges.items():
            if len(edge_list) > 0:
                edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
                data[src_type, edge_type, dst_type].edge_index = edge_index
        
        self.data = data
        return data
    
    def get_node(self, node_type: str, node_idx: int) -> Optional[GraphNode]:
        """Get a specific node by type and index."""
        if node_type in self.nodes and node_idx < len(self.nodes[node_type]):
            return self.nodes[node_type][node_idx]
        return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get graph statistics."""
        stats = {
            "node_types": {},
            "edge_types": {},
            "total_nodes": 0,
            "total_edges": 0
        }
        
        # Count nodes by type
        for node_type, node_list in self.nodes.items():
            count = len(node_list)
            stats["node_types"][node_type] = count
            stats["total_nodes"] += count
        
        # Count edges by type
        for (src_type, edge_type, dst_type), edge_list in self.edges.items():
            count = len(edge_list)
            edge_key = f"{src_type} -> {edge_type} -> {dst_type}"
            stats["edge_types"][edge_key] = count
            stats["total_edges"] += count
        
        return stats
    
    def print_summary(self):
        """Print a summary of the graph."""
        stats = self.get_statistics()
        print("=" * 70)
        print("Graph Summary")
        print("=" * 70)
        print(f"Total Nodes: {stats['total_nodes']}")
        print(f"Total Edges: {stats['total_edges']}")
        print()
        print("Node Types:")
        for node_type, count in stats['node_types'].items():
            print(f"  - {node_type:<20} {count:>6} nodes")
        print()
        print("Edge Types:")
        for edge_key, count in stats['edge_types'].items():
            print(f"  - {edge_key:<50} {count:>6} edges")
        print("=" * 70)
    
    def _escape_cypher_string(self, value: Any) -> str:
        """Escape a value for use in Cypher queries."""
        if value is None:
            return "null"
        elif isinstance(value, bool):
            return "true" if value else "false"
        elif isinstance(value, (int, float)):
            return str(value)
        elif isinstance(value, str):
            # Escape quotes and backslashes
            escaped = value.replace("\\", "\\\\").replace("'", "\\'")
            return f"'{escaped}'"
        elif isinstance(value, (list, dict)):
            # Convert to JSON string
            json_str = json.dumps(value).replace("'", "\\'")
            return f"'{json_str}'"
        else:
            # Convert to string and escape
            escaped = str(value).replace("\\", "\\\\").replace("'", "\\'")
            return f"'{escaped}'"
    
    def _get_node_identifier(self, node_type: str, node_idx: int) -> str:
        """Generate a unique identifier for a node."""
        return f"{node_type}_{node_idx}"
    
    def _parse_falkordb_url(self, url: str) -> Dict[str, Any]:
        """
        Parse a FalkorDB/Redis URL to extract connection parameters.
        
        Supports formats:
        - redis://host:port
        - redis://:password@host:port
        - redis://username:password@host:port
        - falkordb://host:port
        - falkordb://:password@host:port
        
        Args:
            url: Connection URL
            
        Returns:
            Dictionary with host, port, password, db_index, username
        """
        parsed = urlparse(url)
        
        # Extract host and port
        host = parsed.hostname or "localhost"
        port = parsed.port or 6379
        
        # Extract password
        password = parsed.password
        
        # Extract username
        username = parsed.username
        
        # Extract db_index from path or query params
        db_index = 0
        if parsed.path and len(parsed.path) > 1:
            try:
                db_index = int(parsed.path.lstrip('/'))
            except ValueError:
                pass
        
        query_params = parse_qs(parsed.query)
        if 'db' in query_params:
            try:
                db_index = int(query_params['db'][0])
            except (ValueError, IndexError):
                pass
        
        return {
            'host': host,
            'port': port,
            'password': password,
            'username': username,
            'db_index': db_index
        }
    
    def save_to_falkordb(self, graph_name: str, host: Optional[str] = None, 
                         port: Optional[int] = None, db_index: int = 0,
                         password: Optional[str] = None, username: Optional[str] = None,
                         url: Optional[str] = None) -> bool:
        """
        Save the heterogeneous graph to FalkorDB (supports online/cloud instances).
        
        Args:
            graph_name: Name of the graph in FalkorDB
            host: FalkorDB host (default: localhost, or from URL)
            port: FalkorDB port (default: 6379, or from URL)
            db_index: Redis database index (default: 0, or from URL)
            password: Password for authentication (optional, or from URL)
            username: Username for authentication (optional, or from URL)
            url: Connection URL (e.g., 'redis://:password@host:port' or 
                 'falkordb://host:port'). If provided, overrides individual parameters.
            
        Returns:
            True if successful, False otherwise
            
        Examples:
            # Using URL (recommended for online/cloud instances)
            graph.save_to_falkordb('my_graph', url='redis://:mypassword@myhost.com:6379')
            
            # Using individual parameters
            graph.save_to_falkordb('my_graph', host='myhost.com', port=6379, password='mypassword')
            
            # Local instance
            graph.save_to_falkordb('my_graph', host='localhost', port=6379)
        """
        try:
            from redis import Redis
            
            # Parse URL if provided
            if url:
                conn_params = self._parse_falkordb_url(url)
                host = conn_params['host']
                port = conn_params['port']
                password = password or conn_params['password']
                username = username or conn_params['username']
                db_index = conn_params['db_index']
            else:
                # Use defaults if not provided
                host = host or "localhost"
                port = port or 6379
            
            # Try to import FalkorDB client, fall back to redisgraph
            try:
                from falkordb import FalkorDB
                # Use FalkorDB client (supports online instances)
                if password:
                    # FalkorDB client with authentication
                    db = FalkorDB(host=host, port=port, username=username, password=password)
                else:
                    db = FalkorDB(host=host, port=port)
                graph = db.select_graph(graph_name)
                use_falkordb_client = True
            except ImportError:
                # Fall back to redisgraph (for RedisGraph/FalkorDB compatibility)
                try:
                    from redisgraph import Graph
                    # Connect to Redis with authentication if provided
                    if password:
                        if username:
                            r = Redis(host=host, port=port, db=db_index, 
                                     password=password, username=username, 
                                     decode_responses=True)
                        else:
                            r = Redis(host=host, port=port, db=db_index, 
                                     password=password, decode_responses=True)
                    else:
                        r = Redis(host=host, port=port, db=db_index, decode_responses=True)
                    # Create or get graph
                    graph = Graph(graph_name, r)
                    use_falkordb_client = False
                except ImportError:
                    raise ImportError("Neither falkordb nor redisgraph packages are available")
            
            # Clear existing graph if it exists
            try:
                graph.delete()
            except:
                pass  # Graph doesn't exist yet
            
            # Create a mapping from (node_type, node_idx) to unique ID
            node_id_map: Dict[Tuple[str, int], str] = {}
            
            # Add all nodes first
            for node_type, node_list in self.nodes.items():
                for node_idx, node in enumerate(node_list):
                    node_id = self._get_node_identifier(node_type, node_idx)
                    node_id_map[(node_type, node_idx)] = node_id
                    
                    # Build properties string
                    props = []
                    props.append(f"id: {self._escape_cypher_string(node_id)}")
                    props.append(f"node_type: {self._escape_cypher_string(node_type)}")
                    props.append(f"node_idx: {node_idx}")
                    
                    # Add all node attributes
                    for key, value in node.attributes.items():
                        if value is not None:
                            props.append(f"{key}: {self._escape_cypher_string(value)}")
                    
                    props_str = ", ".join(props)
                    
                    # Create node with label matching node_type
                    query = f"CREATE (n:{node_type} {{{props_str}}})"
                    graph.query(query)
            
            # Add all edges
            for (src_type, edge_type, dst_type), edge_list in self.edges.items():
                for src_idx, dst_idx in edge_list:
                    src_id = node_id_map.get((src_type, src_idx))
                    dst_id = node_id_map.get((dst_type, dst_idx))
                    
                    if src_id is None or dst_id is None:
                        continue
                    
                    # Create edge with relationship type
                    query = (
                        f"MATCH (a:{src_type} {{id: {self._escape_cypher_string(src_id)}}}), "
                        f"(b:{dst_type} {{id: {self._escape_cypher_string(dst_id)}}}) "
                        f"CREATE (a)-[r:{edge_type}]->(b)"
                    )
                    graph.query(query)
            
            print(f"Graph '{graph_name}' successfully saved to FalkorDB")
            return True
            
        except ImportError as e:
            print("Error: FalkorDB client packages are required.")
            print("Install one of the following:")
            print("  pip install falkordb redis")
            print("  OR")
            print("  pip install redis redisgraph")
            print(f"Import error: {e}")
            return False
        except Exception as e:
            print(f"Error saving graph to FalkorDB: {e}")
            return False
    
    def export_to_csv_for_falkordb(self, output_dir: str) -> Tuple[str, str]:
        """
        Export the graph to CSV files for bulk loading into FalkorDB.
        
        Args:
            output_dir: Directory to save CSV files
            
        Returns:
            Tuple of (nodes_csv_path, edges_csv_path)
        """
        os.makedirs(output_dir, exist_ok=True)
        
        nodes_csv_path = os.path.join(output_dir, "nodes.csv")
        edges_csv_path = os.path.join(output_dir, "edges.csv")
        
        # Collect all unique attribute keys across all nodes
        all_node_attrs = set()
        for node_list in self.nodes.values():
            for node in node_list:
                all_node_attrs.update(node.attributes.keys())
        
        # Standard columns: id, node_type, node_idx, plus all attributes
        node_columns = ["id", "node_type", "node_idx"] + sorted(all_node_attrs)
        
        # Write nodes CSV
        with open(nodes_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(node_columns)
            
            for node_type, node_list in self.nodes.items():
                for node_idx, node in enumerate(node_list):
                    node_id = self._get_node_identifier(node_type, node_idx)
                    row = [node_id, node_type, node_idx]
                    # Add attribute values in the same order as columns
                    for attr in sorted(all_node_attrs):
                        value = node.attributes.get(attr, "")
                        # Convert complex types to JSON strings
                        if isinstance(value, (dict, list)):
                            value = json.dumps(value)
                        row.append(value)
                    writer.writerow(row)
        
        # Write edges CSV
        with open(edges_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["src_id", "src_type", "dst_id", "dst_type", "edge_type"])
            
            for (src_type, edge_type, dst_type), edge_list in self.edges.items():
                for src_idx, dst_idx in edge_list:
                    src_id = self._get_node_identifier(src_type, src_idx)
                    dst_id = self._get_node_identifier(dst_type, dst_idx)
                    writer.writerow([src_id, src_type, dst_id, dst_type, edge_type])
        
        print(f"Graph exported to CSV files:")
        print(f"  Nodes: {nodes_csv_path}")
        print(f"  Edges: {edges_csv_path}")
        
        return nodes_csv_path, edges_csv_path
