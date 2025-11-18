#!/usr/bin/env python3
"""
Test script for loading a graph from pickle file and opening it in FalkorDB.

This script:
1. Loads a HeteroGraph from a pickle file in graph-builder/cache/
2. Saves the graph to FalkorDB (supports online/cloud instances)
3. Optionally exports to CSV for bulk loading
4. Performs basic queries to verify the graph was loaded correctly

Usage Examples:

1. Using environment variables (recommended for online/cloud):
   export FALKORDB_URL="redis://:password@your-host.com:6379"
   python graph-builder/test_falkordb_export.py

   OR

   export FALKORDB_HOST="your-host.com"
   export FALKORDB_PORT="6379"
   export FALKORDB_PASSWORD="your-password"
   python graph-builder/test_falkordb_export.py

2. Using local FalkorDB instance:
   docker run --rm -p 6379:6379 falkordb/falkordb
   python graph-builder/test_falkordb_export.py

3. Programmatically:
   from HetreoGraph import HeteroGraph
   graph = load_graph_from_pickle("graph-builder/cache/complete_graph.pkl")
   graph.save_to_falkordb('my_graph', url='redis://:password@host:port')
"""

import sys
import os
import pickle
import glob
from pathlib import Path
from typing import Optional

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, 'graph-builder')

from HetreoGraph import HeteroGraph


def find_pickle_files(cache_dir: str = "graph-builder/cache") -> list:
    """Find all pickle files in the cache directory."""
    pattern = os.path.join(cache_dir, "*.pkl")
    files = glob.glob(pattern)
    return files


def load_graph_from_pickle(pickle_path: str) -> HeteroGraph:
    """Load a HeteroGraph from a pickle file."""
    print(f"Loading graph from: {pickle_path}")
    try:
        with open(pickle_path, 'rb') as f:
            graph = pickle.load(f)
        print(f"✓ Graph loaded successfully")
        return graph
    except Exception as e:
        print(f"✗ Error loading graph: {e}")
        raise


def test_falkordb_export(graph: HeteroGraph, graph_name: str = "test_graph",
                        host: Optional[str] = None, port: Optional[int] = None, 
                        db_index: int = 0, password: Optional[str] = None,
                        username: Optional[str] = None, url: Optional[str] = None):
    """Test exporting graph to FalkorDB (supports online/cloud instances)."""
    print("\n" + "=" * 80)
    print("Testing FalkorDB Export")
    print("=" * 80)
    
    # Print graph statistics
    stats = graph.get_statistics()
    print(f"\nGraph Statistics:")
    print(f"  Total nodes: {stats['total_nodes']}")
    print(f"  Total edges: {stats['total_edges']}")
    print(f"  Node types: {list(stats['node_types'].keys())}")
    print(f"  Edge types: {list(stats['edge_types'].keys())}")
    
    # Try to save to FalkorDB
    print(f"\nSaving graph '{graph_name}' to FalkorDB...")
    if url:
        print(f"  Connection URL: {url.split('@')[-1] if '@' in url else url}")  # Hide password in output
    else:
        print(f"  Host: {host or 'localhost'}")
        print(f"  Port: {port or 6379}")
        print(f"  DB Index: {db_index}")
        if password:
            print(f"  Authentication: {'Yes' if password else 'No'}")
    
    success = graph.save_to_falkordb(
        graph_name=graph_name,
        host=host,
        port=port,
        db_index=db_index,
        password=password,
        username=username,
        url=url
    )
    
    if success:
        print("\n✓ Graph successfully saved to FalkorDB")
        
        # Try to query the graph
        try:
            from redis import Redis
            
            # Parse URL if provided
            if url:
                conn_params = graph._parse_falkordb_url(url)
                query_host = conn_params['host']
                query_port = conn_params['port']
                query_password = conn_params['password']
                query_username = conn_params['username']
                query_db_index = conn_params['db_index']
            else:
                query_host = host or "localhost"
                query_port = port or 6379
                query_password = password
                query_username = username
                query_db_index = db_index
            
            # Try FalkorDB client first, then fall back to redisgraph
            try:
                from falkordb import FalkorDB
                if query_password:
                    db = FalkorDB(host=query_host, port=query_port, username=query_username, password=query_password)
                else:
                    db = FalkorDB(host=query_host, port=query_port)
                graph_db = db.select_graph(graph_name)
            except ImportError:
                from redisgraph import Graph
                if query_password:
                    if query_username:
                        r = Redis(host=query_host, port=query_port, db=query_db_index,
                                 password=query_password, username=query_username,
                                 decode_responses=True)
                    else:
                        r = Redis(host=query_host, port=query_port, db=query_db_index,
                                 password=query_password, decode_responses=True)
                else:
                    r = Redis(host=query_host, port=query_port, db=query_db_index, 
                             decode_responses=True)
                graph_db = Graph(graph_name, r)
            
            # Count nodes
            result = graph_db.query("MATCH (n) RETURN count(n) as node_count")
            node_count = result.result_set[0][0] if result.result_set else 0
            print(f"\n✓ Verified: {node_count} nodes in FalkorDB")
            
            # Count edges
            result = graph_db.query("MATCH ()-[r]->() RETURN count(r) as edge_count")
            edge_count = result.result_set[0][0] if result.result_set else 0
            print(f"✓ Verified: {edge_count} edges in FalkorDB")
            
            # Show sample nodes by type
            print("\nSample nodes by type:")
            for node_type in stats['node_types'].keys():
                result = graph_db.query(
                    f"MATCH (n:{node_type}) RETURN n.id as id, n.node_type as type LIMIT 3"
                )
                if result.result_set:
                    print(f"  {node_type}: {len(result.result_set)} sample(s)")
                    for row in result.result_set[:3]:
                        print(f"    - {row[0]} ({row[1]})")
            
            # Show sample edges
            print("\nSample edges:")
            result = graph_db.query(
                "MATCH (a)-[r]->(b) RETURN type(r) as rel_type, a.id as src, b.id as dst LIMIT 5"
            )
            if result.result_set:
                for row in result.result_set:
                    print(f"  {row[1]} -[{row[0]}]-> {row[2]}")
            
        except Exception as e:
            print(f"\n⚠ Could not verify graph in FalkorDB: {e}")
            print("  Graph may have been saved, but verification failed.")
    else:
        print("\n✗ Failed to save graph to FalkorDB")
        print("  Make sure FalkorDB is running and redis/redisgraph packages are installed")


def test_csv_export(graph: HeteroGraph, output_dir: str = "graph-builder/cache/falkordb_export"):
    """Test exporting graph to CSV files."""
    print("\n" + "=" * 80)
    print("Testing CSV Export")
    print("=" * 80)
    
    nodes_csv, edges_csv = graph.export_to_csv_for_falkordb(output_dir)
    
    # Check file sizes
    nodes_size = os.path.getsize(nodes_csv) if os.path.exists(nodes_csv) else 0
    edges_size = os.path.getsize(edges_csv) if os.path.exists(edges_csv) else 0
    
    print(f"\n✓ CSV files created:")
    print(f"  Nodes CSV: {nodes_csv} ({nodes_size:,} bytes)")
    print(f"  Edges CSV: {edges_csv} ({edges_size:,} bytes)")


def main():
    """Main test function."""
    print("=" * 80)
    print("FalkorDB Export Test")
    print("=" * 80)
    
    # Find pickle files
    pickle_files = find_pickle_files()
    
    if not pickle_files:
        print("\n✗ No pickle files found in graph-builder/cache/")
        print("  Please ensure there are .pkl files in the cache directory")
        return
    
    print(f"\nFound {len(pickle_files)} pickle file(s):")
    for i, f in enumerate(pickle_files, 1):
        print(f"  {i}. {f}")
    
    pickle_path = 'graph-builder\cache\\refined_graph_with_states_and_params_and_traj_edges.pkl'
    if len(pickle_files) > 1:
        print(f"\nUsing first file: {pickle_path}")
        print("  (Modify the script to use a different file)")
    
    # Load graph
    try:
        graph = load_graph_from_pickle(pickle_path)
    except Exception as e:
        print(f"\n✗ Failed to load graph: {e}")
        return
    
    # Extract graph name from filename
    graph_name = Path(pickle_path).stem  # e.g., "complete_graph" from "complete_graph.pkl"
    
    # Test CSV export
    test_csv_export(graph)
    
    # Test FalkorDB export
    # Check for connection URL or credentials from environment variables
    falkordb_url = None
    falkordb_host = 'r-6jissuruar.instance-iq67zb2r2.hc-2uaqqpjgg.us-east-2.aws.f2e0a955bb84.cloud'
    falkordb_port = '55061'
    falkordb_password = 'agent'
    falkordb_username = 'falkordb'
    
    print("\n" + "=" * 80)
    print("FalkorDB Connection Configuration")
    print("=" * 80)
    
    if falkordb_url:
        print("Using connection URL from FALKORDB_URL environment variable")
        print("  (Password hidden in output)")
    elif falkordb_host:
        print(f"Using connection from environment variables:")
        print(f"  Host: {falkordb_host}")
        if falkordb_port:
            print(f"  Port: {falkordb_port}")
        if falkordb_password:
            print(f"  Authentication: Yes")
    else:
        print("Note: FalkorDB export requires FalkorDB to be running.")
        print("Options:")
        print("  1. Set FALKORDB_URL environment variable (e.g., redis://:password@host:port)")
        print("  2. Set FALKORDB_HOST, FALKORDB_PORT, FALKORDB_PASSWORD environment variables")
        print("  3. Use local instance: docker run --rm -p 6379:6379 falkordb/falkordb")
    print("=" * 80)
    
    test_falkordb_export(
        graph, 
        graph_name=graph_name,
        url=falkordb_url,
        host=falkordb_host,
        port=falkordb_port,
        password=falkordb_password,
        username=falkordb_username
    )
    
    print("\n" + "=" * 80)
    print("Test Complete")
    print("=" * 80)


if __name__ == "__main__":
    main()

