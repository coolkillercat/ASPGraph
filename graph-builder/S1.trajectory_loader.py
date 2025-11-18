"""
Test script for APITrajectoryLoader.

This script demonstrates how to:
1. Build a complete graph from API documentation
2. Load API trajectories from successful tasks
3. Analyze API dependencies and frequencies
"""

import os
import sys
from appworld_loader import APITrajectoryLoader

def main():
    # Paths
    api_docs_dir = "./data/api_docs/standard"
    tasks_path = "./experiments/outputs/legacy_react_code_agent/openai/gpt-4o-2024-05-13/train/tasks"
    cache_path = "./graph-builder/cache/complete_graph.pkl"
    
    print("=" * 80)
    print("APITrajectoryLoader Test")
    print("=" * 80)
    print()
    
    # Step 1: Build complete graph from API docs
    print("Step 1: Building complete graph from API documentation...")
    print(f"API docs directory: {api_docs_dir}")
    print()
    
    graph = APITrajectoryLoader.build_complete_graph_from_api_docs(
        api_docs_dir=api_docs_dir,
        cache_path=cache_path
    )
    
    # Print graph statistics
    graph_stats = graph.get_statistics()
    print("\nGraph Statistics:")
    print(f"  Total nodes: {graph_stats['total_nodes']}")
    print(f"  Total edges: {graph_stats['total_edges']}")
    print(f"  Node types: {graph_stats['node_types']}")
    print()
    
    # Step 2: Create trajectory loader with the graph
    print("Step 2: Creating trajectory loader...")
    trajectory_loader = APITrajectoryLoader(graph=graph)
    print()
    
    # Step 3: Load trajectories from successful tasks
    print("Step 3: Loading trajectories from successful tasks...")
    print(f"Tasks path: {tasks_path}")
    print()
    
    if os.path.exists(tasks_path):
        stats = trajectory_loader.load_trajectories_from_tasks(
            tasks_base_path=tasks_path,
            success_only=False
        )
        
        print("Trajectory Loading Statistics:")
        print(f"  Total tasks found: {stats['total_tasks']}")
        print(f"  Successful tasks: {stats['successful_tasks']}")
        print(f"  Failed tasks: {stats['failed_tasks']}")
        print(f"  Trajectories loaded: {stats['trajectories_loaded']}")
        print(f"  Total API calls: {stats['total_api_calls']}")
        print(f"  Unique dependency edges: {stats['unique_edges']}")
        print()
        
        # Step 4: Analyze API dependencies
        print("Step 4: Analyzing API dependencies...")
        api_stats = trajectory_loader.get_api_statistics()
        
        print(f"  Total API nodes: {api_stats['total_api_nodes']}")
        print(f"  Total dependency edges: {api_stats['total_dependency_edges']}")
        print(f"  Unique edges: {api_stats['unique_edges']}")
        print(f"  Total edge occurrences: {api_stats['total_edge_occurrences']}")
        print()
        
        if api_stats['most_common_edges']:
            print("  Most common API dependencies:")
            for i, edge in enumerate(api_stats['most_common_edges'], 1):
                print(f"    {i}. {edge['from']} -> {edge['to']} (frequency: {edge['frequency']})")
        print()
        
        # Step 4b: Print top 20 non-loop edges
        print("Step 4b: Top 20 most common API dependencies (excluding loops)...")
        # Filter out loops (where src_idx == dst_idx) and get top 20
        non_loop_edges = [
            ((src_idx, dst_idx), freq)
            for (src_idx, dst_idx), freq in trajectory_loader.edge_frequencies.items()
            if src_idx != dst_idx  # Exclude loops
        ]
        
        # Sort by frequency (descending) and take top 20
        non_loop_edges_sorted = sorted(non_loop_edges, key=lambda x: x[1], reverse=True)[:50]
        
        if non_loop_edges_sorted:
            print("  Top 50 non-loop API dependencies:")
            for i, ((src_idx, dst_idx), freq) in enumerate(non_loop_edges_sorted, 1):
                src_node = graph.get_node('api', src_idx)
                dst_node = graph.get_node('api', dst_idx)
                
                if src_node and dst_node:
                    src_name = f"{src_node.attributes.get('app_name')}.{src_node.attributes.get('api_name')}"
                    dst_name = f"{dst_node.attributes.get('app_name')}.{dst_node.attributes.get('api_name')}"
                    print(f"    {i:2d}. {src_name} -> {dst_name} (frequency: {freq:3d})")
        else:
            print("  No non-loop edges found.")
        print()
        
        # Step 5: Save the graph with trajectories
        output_path = "../graph-builder/cache/graph_with_trajectories.pkl"
        print(f"Step 5: Saving graph with trajectories to {output_path}...")
        APITrajectoryLoader.save_graph(graph, output_path)
        print()
        
    else:
        print(f"Tasks path does not exist: {tasks_path}")
        print("Skipping trajectory loading.")
        print()
    
    print("=" * 80)
    print("Test completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()

