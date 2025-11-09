#!/usr/bin/env python3
"""
Test script for AppWorld HeteroGraph with Amazon API docs.
"""

from HetreoGraph import HeteroGraph
from appworld_loader import AppWorldGraphLoader


def test_amazon_api():
    """Test the implementation with Amazon API docs."""
    print("Testing AppWorld HeteroGraph with Amazon API docs...")
    print()
    
    # Create graph and loader
    graph = HeteroGraph()
    loader = AppWorldGraphLoader(graph)
    
    # Load Amazon API docs
    json_path = "data/api_docs/standard/amazon.json"
    print(f"Loading API docs from: {json_path}")
    loader.load_from_json_file(json_path)
    print()
    
    # Print summary
    graph.print_summary()
    print()
    
    # Build PyTorch Geometric graph
    print("Building PyTorch Geometric HeteroData...")
    hetero_data = graph.build_pytorch_geometric_graph()
    print()
    
    # Print HeteroData structure
    print("PyTorch Geometric HeteroData Structure:")
    print("=" * 70)
    print(hetero_data)
    print("=" * 70)
    print()
    
    # Show details of first few APIs
    print("Sample API Details:")
    print("=" * 70)
    for i in range(min(3, len(graph.nodes.get('api', [])))):
        details = loader.get_api_details(i)
        if details:
            print(f"\n📍 API {i}: {details['api']['api_name']}")
            print(f"   Method: {details['api']['method']}")
            print(f"   Path: {details['api']['path']}")
            print(f"   Description: {details['api']['description']}")
            
            print(f"\n   Input Parameters ({len(details['input_parameters'])}):")
            for param in details['input_parameters']:
                req_str = "required" if param['required'] else "optional"
                print(f"     • {param['name']} (type={param['type']}, {req_str})")
            
            print(f"\n   Output Parameters ({len(details['output_parameters'])}):")
            for param in details['output_parameters'][:5]:  # Show first 5
                print(f"     • {param['name']} (type={param['type']})")
            if len(details['output_parameters']) > 5:
                print(f"     ... and {len(details['output_parameters']) - 5} more")
            
            print(f"\n   States ({len(details['states'])}):")
            for state in details['states']:
                status = "✓" if state['is_success_status'] else "✗"
                print(f"     {status} {state['description']}")
    print("=" * 70)
    
    return graph, loader


if __name__ == "__main__":
    test_amazon_api()

