#!/usr/bin/env python3
"""Test and visualize the HeteroGraph implementation."""

import sys
sys.path.insert(0, 'graph-builder')

from HetreoGraph import HeteroGraph
from appworld_loader import AppWorldGraphLoader

def main():
    # Create graph and loader
    graph = HeteroGraph()
    loader = AppWorldGraphLoader(graph)
    
    # Load Amazon API docs
    print("Loading Amazon API docs...")
    loader.load_from_json_file("data/api_docs/standard/amazon.json")
    
    # Print summary
    graph.print_summary()
    
    # Build PyTorch Geometric graph
    hetero_data = graph.build_pytorch_geometric_graph()
    print("\nPyTorch Geometric HeteroData:")
    print(hetero_data)
    
    # Show sample API
    print("\n" + "="*70)
    print("Sample API (signup):")
    print("="*70)
    details = loader.get_api_details(1)  # signup API
    if details:
        print(f"API: {details['api']['api_name']}")
        print(f"Method: {details['api']['method']}")
        print(f"Path: {details['api']['path']}")
        print(f"\nInput Parameters ({len(details['input_parameters'])}):")
        for param in details['input_parameters']:
            print(f"  • {param['name']}: {param['type']} (required={param['required']})")
        print(f"\nOutput Parameters ({len(details['output_parameters'])}):")
        for param in details['output_parameters'][:5]:
            print(f"  • {param['name']}: {param['type']}")
        if len(details['output_parameters']) > 5:
            print(f"  ... and {len(details['output_parameters']) - 5} more")
        print(f"\nResponse States ({len(details['states'])}):")
        for state in details['states']:
            print(f"  • {state['description']} (success={state['is_success_status']})")
    
    # Visualize graph
    print("\n" + "="*70)
    print("Generating visualization...")
    print("="*70)
    visualize_graph(graph, loader)

def visualize_graph(graph: HeteroGraph, loader: AppWorldGraphLoader):
    """Create a visualization of the graph structure."""
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
        from matplotlib.patches import FancyBboxPatch
        
        # Create a directed graph
        G = nx.DiGraph()
        
        # Sample a subset of nodes for visualization (first 3 APIs)
        num_apis_to_show = 10
        api_nodes_to_show = list(range(min(num_apis_to_show, len(graph.nodes.get('api', [])))))
        
        # Track node positions by type
        node_colors = []
        node_labels = {}
        pos = {}
        
        y_offset = 0
        for api_idx in api_nodes_to_show:
            api_node = graph.get_node('api', api_idx)
            if not api_node:
                continue
            
            api_name = api_node.attributes['api_name']
            api_node_id = f"api_{api_idx}"
            G.add_node(api_node_id)
            node_labels[api_node_id] = f"API:\n{api_name}"
            pos[api_node_id] = (0, y_offset)
            node_colors.append('#FF6B6B')  # Red for API
            
            # Get details for this API
            details = loader.get_api_details(api_idx)
            if not details:
                continue
            
            # Add input parameters
            param_y = y_offset
            for i, param in enumerate(details['input_parameters'][:3]):  # Max 3 params
                param_node_id = f"in_param_{api_idx}_{i}"
                G.add_node(param_node_id)
                node_labels[param_node_id] = f"IN:\n{param['name']}\n({param['type']})"
                pos[param_node_id] = (-2, param_y + i * 0.5)
                node_colors.append('#4ECDC4')  # Teal for input params
                G.add_edge(param_node_id, api_node_id)
            
            # Add states
            state_y = y_offset
            for j, state in enumerate(details['states']):
                state_node_id = f"state_{api_idx}_{j}"
                G.add_node(state_node_id)
                state_label = "✓" if state['is_success_status'] else "✗"
                node_labels[state_node_id] = f"STATE:\n{state_label}"
                pos[state_node_id] = (2, state_y + j * 1.5)
                node_colors.append('#95E1D3' if state['is_success_status'] else '#F38181')
                G.add_edge(api_node_id, state_node_id)
            
            # Add output parameters (linked directly to API)
            output_y = y_offset + 0.5
            for k, output_param in enumerate(details['output_parameters'][:3]):  # Max 3 params
                out_param_node_id = f"out_param_{api_idx}_{k}"
                G.add_node(out_param_node_id)
                node_labels[out_param_node_id] = f"OUT:\n{output_param['name']}\n({output_param['type']})"
                pos[out_param_node_id] = (2, output_y + k * 0.5)
                node_colors.append('#FFD93D')  # Yellow for output params
                G.add_edge(api_node_id, out_param_node_id)
            
            y_offset -= 4  # Move down for next API
        
        # Create the plot
        fig, ax = plt.subplots(1, 1, figsize=(16, 12))
        
        # Draw the graph
        nx.draw(G, pos, 
                node_color=node_colors, 
                node_size=3000,
                labels=node_labels,
                font_size=8,
                font_weight='bold',
                arrows=True,
                arrowsize=20,
                arrowstyle='->',
                edge_color='#95a5a6',
                width=2,
                ax=ax,
                node_shape='o')
        
        # Add title and legend
        ax.set_title('AppWorld API HeteroGraph Structure\n(Showing first 3 APIs)', 
                    fontsize=16, fontweight='bold', pad=20)
        
        # Create legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#FF6B6B', label='API Node'),
            Patch(facecolor='#4ECDC4', label='Input Parameter'),
            Patch(facecolor='#95E1D3', label='Success State'),
            Patch(facecolor='#F38181', label='Failure State'),
            Patch(facecolor='#FFD93D', label='Output Parameter')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        plt.tight_layout()
        
        # Save the figure
        output_path = 'graph_visualization.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualization saved to: {output_path}")
        plt.close()
        
    except ImportError as e:
        print(f"⚠ Visualization requires matplotlib and networkx: {e}")
        print("Install with: pip install matplotlib networkx")
        print("\nGenerating text-based visualization instead...")
        text_visualization(graph, loader)

def text_visualization(graph: HeteroGraph, loader: AppWorldGraphLoader):
    """Create a text-based ASCII visualization."""
    print("\nText-based Graph Structure:")
    print("="*70)
    
    # Show first 3 APIs
    for api_idx in range(min(3, len(graph.nodes.get('api', [])))):
        details = loader.get_api_details(api_idx)
        if not details:
            continue
        
        api_name = details['api']['api_name']
        print(f"\n[API] {api_name} ({details['api']['method']})")
        
        # Input parameters
        print("  │")
        print("  ├─── Input Parameters:")
        for param in details['input_parameters']:
            print(f"  │    ├─ {param['name']} ({param['type']})")
        
        # Output parameters
        print("  │")
        print("  ├─── Output Parameters:")
        for param in details['output_parameters'][:5]:  # Show first 5
            print(f"  │    ├─ {param['name']} ({param['type']})")
        if len(details['output_parameters']) > 5:
            print(f"  │    └─ ... and {len(details['output_parameters']) - 5} more")
        
        # States
        print("  │")
        print("  └─── Response States:")
        for state in details['states']:
            status = "✓ Success" if state['is_success_status'] else "✗ Failure"
            print(f"       └─ [{status}]")

if __name__ == "__main__":
    main()

