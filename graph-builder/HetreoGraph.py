import json
from typing import Dict, List, Any, Tuple, Optional
import torch
from torch_geometric.data import HeteroData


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
