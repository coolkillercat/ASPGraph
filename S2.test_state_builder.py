#!/usr/bin/env python3
"""
Test script for StateBuilder.

Tests the state builder functionality using real APIs and trajectories:
- Prompt template loading
- State refinement (using real OpenAI GPT-4o)
- Trajectory processing with real data
- State edge creation and frequency tracking
"""

import sys
import os
import json
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

sys.path.insert(0, 'graph-builder')

from appworld_loader import APITrajectoryLoader
from state_builder import StateBuilder
from HetreoGraph import HeteroGraph


def get_openai_api_key():
    """Get OpenAI API key from environment."""
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment variables.\n"
            "Please create a .env file with: OPENAI_API_KEY=your_key_here\n"
            "Or set the environment variable directly."
        )
    return api_key


def test_prompt_template_loading():
    """Test that prompt template loads correctly."""
    print("="*80)
    print("TEST 1: Prompt Template Loading")
    print("="*80)
    
    # Build a minimal graph just for initialization
    graph = APITrajectoryLoader.build_complete_graph_from_api_docs(
        api_docs_dir="./data/api_docs/standard",
        cache_path="./graph-builder/cache/complete_graph.pkl"
    )
    
    # Get API key from environment
    api_key = get_openai_api_key()
    
    builder = StateBuilder(graph, openai_api_key=api_key)
    
    # Check that prompt template was loaded
    assert builder._prompt_template is not None
    assert "{api_name}" in builder._prompt_template
    assert "{method}" in builder._prompt_template
    assert "{api_description}" in builder._prompt_template
    
    print("✓ Prompt template loaded successfully")
    print(f"  Template length: {len(builder._prompt_template)} characters")
    print()


def test_state_refinement_with_real_apis():
    """Test state refinement with real APIs from API docs using real OpenAI."""
    print("="*80)
    print("TEST 2: State Refinement with Real APIs (Real OpenAI GPT-4o)")
    print("="*80)
    
    # Build graph from real API docs
    graph = APITrajectoryLoader.build_complete_graph_from_api_docs(
        api_docs_dir="./data/api_docs/standard",
        cache_path="./graph-builder/cache/complete_graph.pkl"
    )
    
    # Count non-GET APIs
    non_get_apis = []
    if 'api' in graph.nodes:
        for idx, api_node in enumerate(graph.nodes['api']):
            method = api_node.attributes.get('method', '').upper()
            if method != 'GET':
                non_get_apis.append((idx, api_node))
    
    print(f"Found {len(non_get_apis)} non-GET APIs")
    
    if len(non_get_apis) == 0:
        print("⚠ No non-GET APIs found, skipping refinement test")
        print()
        return
    
    # Show first few non-GET APIs
    print("\nSample non-GET APIs:")
    for i, (idx, api_node) in enumerate(non_get_apis[:5]):
        app_name = api_node.attributes.get('app_name', 'unknown')
        api_name = api_node.attributes.get('api_name', 'unknown')
        method = api_node.attributes.get('method', 'unknown')
        print(f"  {i+1}. {app_name}.{api_name} ({method})")
    print()
    
    # Get API key from environment
    api_key = get_openai_api_key()
    
    builder = StateBuilder(graph, openai_api_key=api_key)
    
    # Refine states (will call real OpenAI)
    print("Refining success states for non-GET APIs using GPT-4o...")
    print("This may take a while depending on the number of APIs...")
    builder.refine_success_states_for_non_get_apis()
    
    # Check that some states were updated
    refined_count = 0
    sample_refined = []
    for idx, api_node in non_get_apis[:10]:  # Check first 10
        success_state_idx = builder._get_api_success_state(idx)
        if success_state_idx is not None:
            state_node = graph.get_node('state', success_state_idx)
            if state_node and state_node.attributes.get('state_name'):
                refined_count += 1
                state_name = state_node.attributes.get('state_name', '')
                if state_name not in ['success', 'failure']:
                    sample_refined.append({
                        'api': f"{api_node.attributes.get('app_name')}.{api_node.attributes.get('api_name')}",
                        'state': state_name,
                        'description': state_node.attributes.get('description', '')[:60]
                    })
    
    print(f"✓ Refined {refined_count} state nodes (checked first 10 non-GET APIs)")
    if sample_refined:
        print("\nSample refined states:")
        for item in sample_refined[:5]:
            print(f"  - {item['api']} -> {item['state']}")
            print(f"    {item['description']}")
    print()


def test_trajectory_processing_with_real_data():
    """Test trajectory processing with real trajectories."""
    print("="*80)
    print("TEST 3: Trajectory Processing with Real Data")
    print("="*80)
    
    # Paths
    api_docs_dir = "./data/api_docs/standard"
    tasks_path = "./experiments/outputs/legacy_react_code_agent/openai/gpt-4o-2024-05-13/train/tasks"
    cache_path = "./graph-builder/cache/complete_graph.pkl"
    
    # Build graph from real API docs
    print("Building graph from API documentation...")
    graph = APITrajectoryLoader.build_complete_graph_from_api_docs(
        api_docs_dir=api_docs_dir,
        cache_path=cache_path
    )
    
    graph_stats = graph.get_statistics()
    print(f"  Total nodes: {graph_stats['total_nodes']}")
    print(f"  Total edges: {graph_stats['total_edges']}")
    print()
    
    # Get API key from environment
    api_key = get_openai_api_key()
    
    builder = StateBuilder(graph, openai_api_key=api_key)
    
    # Refine states first (using real OpenAI)
    print("Refining success states using GPT-4o...")
    print("This may take a while depending on the number of APIs...")
    builder.refine_success_states_for_non_get_apis()
    print()
    
    # Load trajectories from real tasks
    if not os.path.exists(tasks_path):
        print(f"⚠ Tasks path does not exist: {tasks_path}")
        print("Skipping trajectory processing test.")
        print()
        return
    
    print(f"Loading trajectories from: {tasks_path}")
    stats = builder.load_trajectories_from_tasks(
        tasks_base_path=tasks_path,
        success_only=True  # Only successful tasks
    )
    
    print("\nTrajectory Processing Statistics:")
    print(f"  Total tasks found: {stats['total_tasks']}")
    print(f"  Successful tasks: {stats['successful_tasks']}")
    print(f"  Failed tasks: {stats['failed_tasks']}")
    print(f"  Trajectories processed: {stats['trajectories_processed']}")
    print(f"  Total state edges: {stats['total_state_edges']}")
    print(f"  Unique state edges: {stats['unique_state_edges']}")
    print()
    
    # Verify that edges were created
    assert stats['trajectories_processed'] > 0, "Should have processed at least one trajectory"
    
    # Get statistics
    state_stats = builder.get_statistics()
    print("State Graph Statistics:")
    print(f"  Total state nodes: {state_stats['total_state_nodes']}")
    print(f"  Total state edges: {state_stats['total_state_edges']}")
    print(f"  Unique state edges: {state_stats['unique_state_edges']}")
    print(f"  Total edge occurrences: {state_stats['total_edge_occurrences']}")
    print()
    
    # Show most common state edges
    if state_stats['most_common_state_edges']:
        print("  Most common state edges:")
        for i, edge in enumerate(state_stats['most_common_state_edges'][:10], 1):
            print(f"    {i}. {edge['from']} -> {edge['to']} (frequency: {edge['frequency']})")
    print()
    
    # Print detailed state edge information
    print_detailed_state_edges(builder, graph)
    
    # Save the refined graph
    refined_graph_path = "./graph-builder/cache/refined_graph_with_states.pkl"
    print(f"\nSaving refined graph to: {refined_graph_path}")
    APITrajectoryLoader.save_graph(graph, refined_graph_path)
    print()
    
    # Visualize the state graph
    print("Generating state graph visualization...")
    visualize_state_graph(builder, graph)
    
    print("✓ Trajectory processing successful")
    print()


def test_statistics_with_real_data():
    """Test statistics generation with real data."""
    print("="*80)
    print("TEST 4: Statistics with Real Data")
    print("="*80)
    
    # Build graph from real API docs
    graph = APITrajectoryLoader.build_complete_graph_from_api_docs(
        api_docs_dir="./data/api_docs/standard",
        cache_path="./graph-builder/cache/refined_graph_with_states.pkl"
    )
    
    # Get API key from environment
    api_key = get_openai_api_key()
    
    builder = StateBuilder(graph, openai_api_key=api_key)
    
    # Refine states (using real OpenAI)
    print("Refining success states using GPT-4o...")
    builder.refine_success_states_for_non_get_apis()
    
    # Get statistics
    stats = builder.get_statistics()
    
    print("✓ Statistics generated:")
    print(f"  Total state nodes: {stats['total_state_nodes']}")
    print(f"  Total state edges: {stats['total_state_edges']}")
    print(f"  Unique state edges: {stats['unique_state_edges']}")
    print(f"  Total edge occurrences: {stats['total_edge_occurrences']}")
    print(f"  Most common edges: {len(stats['most_common_state_edges'])}")
    
    assert stats['total_state_nodes'] > 0
    print()


def test_api_matching_with_real_apis():
    """Test API matching from URLs with real APIs."""
    print("="*80)
    print("TEST 5: API Matching with Real APIs")
    print("="*80)
    
    # Build graph from real API docs
    graph = APITrajectoryLoader.build_complete_graph_from_api_docs(
        api_docs_dir="./data/api_docs/standard",
        cache_path="./graph-builder/cache/complete_graph.pkl"
    )
    
    # Find a sample non-GET API
    sample_api = None
    sample_idx = None
    if 'api' in graph.nodes:
        for idx, api_node in enumerate(graph.nodes['api']):
            method = api_node.attributes.get('method', '').upper()
            if method != 'GET':
                sample_api = api_node
                sample_idx = idx
                break
    
    if sample_api is None:
        print("⚠ No non-GET APIs found, skipping matching test")
        print()
        return
    
    # Get API key from environment
    api_key = get_openai_api_key()
    
    builder = StateBuilder(graph, openai_api_key=api_key)
    
    # Test matching
    api_path = sample_api.attributes.get('path', '')
    api_method = sample_api.attributes.get('method', '')
    app_name = sample_api.attributes.get('app_name', '')
    api_name = sample_api.attributes.get('api_name', '')
    
    matched_idx = builder._match_api_to_node(api_path, api_method)
    assert matched_idx == sample_idx, f"Expected {sample_idx}, got {matched_idx}"
    
    print("✓ API matching successful")
    print(f"  Matched URL '{api_path}' {api_method} -> {app_name}.{api_name} (index {matched_idx})")
    print()


def print_detailed_state_edges(builder: StateBuilder, graph: HeteroGraph):
    """Print detailed information about state node edges."""
    print("="*80)
    print("DETAILED STATE EDGE INFORMATION")
    print("="*80)
    print()
    
    edge_type = ('state', 'precedes', 'state')
    edges = graph.edges.get(edge_type, [])
    
    if len(edges) == 0:
        print("No state edges found.")
        print()
        return
    
    # Get all state nodes with their details
    state_nodes = {}
    if 'state' in graph.nodes:
        for idx, state_node in enumerate(graph.nodes['state']):
            state_name = state_node.attributes.get('state_name', 
                          state_node.attributes.get('description', f'state_{idx}'))
            state_nodes[idx] = {
                'name': state_name,
                'description': state_node.attributes.get('description', ''),
                'is_success': state_node.attributes.get('is_success_status', False),
                'related_params': state_node.attributes.get('related_parameters', [])
            }
    
    # Group edges by frequency
    edge_details = []
    for (src_idx, dst_idx), freq in builder.state_edge_frequencies.items():
        src_state = state_nodes.get(src_idx, {'name': f'state_{src_idx}'})
        dst_state = state_nodes.get(dst_idx, {'name': f'state_{dst_idx}'})
        
        edge_details.append({
            'src_idx': src_idx,
            'dst_idx': dst_idx,
            'src_name': src_state['name'],
            'dst_name': dst_state['name'],
            'src_desc': src_state.get('description', ''),
            'dst_desc': dst_state.get('description', ''),
            'frequency': freq
        })
    
    # Sort by frequency (descending)
    edge_details.sort(key=lambda x: x['frequency'], reverse=True)
    
    print(f"Total state edges: {len(edge_details)}")
    print(f"Total edge occurrences: {sum(e['frequency'] for e in edge_details)}")
    print()
    
    # Print top edges with details
    print("Top 20 State Edges (by frequency):")
    print("-" * 80)
    for i, edge in enumerate(edge_details[:20], 1):
        print(f"{i:2d}. [{edge['src_idx']:4d}] {edge['src_name']:<30} -> [{edge['dst_idx']:4d}] {edge['dst_name']:<30}")
        print(f"     Frequency: {edge['frequency']:4d} | Src: {edge['src_desc'][:50]} | Dst: {edge['dst_desc'][:50]}")
        print()
    
    # Print edge distribution statistics
    frequencies = [e['frequency'] for e in edge_details]
    if frequencies:
        print("Edge Frequency Statistics:")
        print(f"  Min frequency: {min(frequencies)}")
        print(f"  Max frequency: {max(frequencies)}")
        print(f"  Average frequency: {sum(frequencies) / len(frequencies):.2f}")
        print(f"  Median frequency: {sorted(frequencies)[len(frequencies)//2]}")
        print()
    
    # Print state node statistics
    print("State Node Statistics:")
    print(f"  Total state nodes: {len(state_nodes)}")
    refined_states = [s for s in state_nodes.values() if s.get('name') != 'success' and s.get('name') != 'failure']
    print(f"  Refined state nodes: {len(refined_states)}")
    print()
    
    # Show sample refined states
    if refined_states:
        print("Sample Refined States:")
        for idx, state_info in list(state_nodes.items())[:10]:
            if state_info.get('name') not in ['success', 'failure']:
                print(f"  [{idx:4d}] {state_info['name']:<30} | {state_info.get('description', '')[:60]}")
                if state_info.get('related_params'):
                    print(f"       Related params: {', '.join(state_info['related_params'])}")
        print()


def visualize_state_graph(builder: StateBuilder, graph: HeteroGraph):
    """Visualize the state graph with edges."""
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
        from matplotlib.patches import Patch
        
        # Create a directed graph for states
        G = nx.DiGraph()
        
        # Get state nodes
        state_nodes = {}
        if 'state' in graph.nodes:
            for idx, state_node in enumerate(graph.nodes['state']):
                state_name = state_node.attributes.get('state_name', 
                              state_node.attributes.get('description', f'state_{idx}'))
                state_nodes[idx] = {
                    'name': state_name,
                    'description': state_node.attributes.get('description', ''),
                    'is_success': state_node.attributes.get('is_success_status', False)
                }
                G.add_node(idx, label=state_name[:30])  # Truncate long names
        
        # Add edges with weights (frequencies)
        edge_type = ('state', 'precedes', 'state')
        edges = graph.edges.get(edge_type, [])
        
        edge_weights = {}
        for (src_idx, dst_idx), freq in builder.state_edge_frequencies.items():
            if src_idx in state_nodes and dst_idx in state_nodes:
                G.add_edge(src_idx, dst_idx, weight=freq)
                edge_weights[(src_idx, dst_idx)] = freq
        
        if len(G.nodes()) == 0:
            print("⚠ No state nodes to visualize")
            return
        
        # Use spring layout for better visualization
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(20, 16))
        
        # Draw nodes
        node_colors = []
        node_labels = {}
        for node_id in G.nodes():
            state_info = state_nodes[node_id]
            node_labels[node_id] = state_info['name'][:25]  # Truncate for display
            # Color by success status
            if state_info['is_success']:
                node_colors.append('#95E1D3')  # Light green for success
            else:
                node_colors.append('#F38181')  # Light red for failure
        
        # Draw edges with width proportional to frequency
        edge_widths = []
        edge_colors = []
        for (src, dst) in G.edges():
            weight = edge_weights.get((src, dst), 1)
            edge_widths.append(max(0.5, min(5.0, weight / 10.0)))  # Scale width
            edge_colors.append('#95a5a6')
        
        nx.draw_networkx_nodes(G, pos, 
                              node_color=node_colors,
                              node_size=2000,
                              alpha=0.9,
                              ax=ax)
        
        nx.draw_networkx_edges(G, pos,
                               width=edge_widths,
                               edge_color=edge_colors,
                               alpha=0.6,
                               arrows=True,
                               arrowsize=20,
                               arrowstyle='->',
                               ax=ax)
        
        nx.draw_networkx_labels(G, pos,
                               labels=node_labels,
                               font_size=8,
                               font_weight='bold',
                               ax=ax)
        
        # Add edge labels for top edges
        top_edges = sorted(edge_weights.items(), key=lambda x: x[1], reverse=True)[:20]
        edge_labels = {}
        for (src, dst), freq in top_edges:
            edge_labels[(src, dst)] = str(freq)
        
        nx.draw_networkx_edge_labels(G, pos,
                                      edge_labels=edge_labels,
                                      font_size=6,
                                      ax=ax)
        
        # Add title and legend
        ax.set_title('State Graph Visualization\n(State Nodes and Their Relationships)', 
                    fontsize=16, fontweight='bold', pad=20)
        
        legend_elements = [
            Patch(facecolor='#95E1D3', label='Success State'),
            Patch(facecolor='#F38181', label='Failure State'),
            Patch(facecolor='#95a5a6', label='State Edge (width = frequency)')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        ax.axis('off')
        plt.tight_layout()
        
        # Save the figure
        output_path = 'graph-builder/cache/state_graph_visualization.png'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ State graph visualization saved to: {output_path}")
        plt.close()
        
    except ImportError as e:
        print(f"⚠ Visualization requires matplotlib and networkx: {e}")
        print("Install with: pip install matplotlib networkx")
        print()
    except Exception as e:
        print(f"⚠ Error generating visualization: {e}")
        import traceback
        traceback.print_exc()
        print()


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("STATE BUILDER TEST SUITE (Using Real APIs and Trajectories)")
    print("="*80 + "\n")
    
    try:
        test_prompt_template_loading()
        test_state_refinement_with_real_apis()
        test_trajectory_processing_with_real_data()
        test_statistics_with_real_data()
        test_api_matching_with_real_apis()
        
        print("="*80)
        print("ALL TESTS PASSED!")
        print("="*80)
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
