#!/usr/bin/env python3
"""Test Venmo API docs, focusing on show_sent_payment_requests."""

import sys
sys.path.insert(0, 'graph-builder')

from HetreoGraph import HeteroGraph
from appworld_loader import AppWorldGraphLoader


def test_venmo_payment_requests():
    """Test Venmo API with focus on show_sent_payment_requests."""
    print("="*80)
    print("VENMO API HETEROGRAPH TEST")
    print("="*80)
    print()
    
    # Create graph and loader
    graph = HeteroGraph()
    loader = AppWorldGraphLoader(graph)
    
    # Load Venmo API docs
    json_path = "data/api_docs/standard/venmo.json"
    print(f"Loading Venmo API docs from: {json_path}")
    loader.load_from_json_file(json_path)
    print()
    
    # Print summary
    graph.print_summary()
    print()
    
    # Find show_sent_payment_requests API
    print("="*80)
    print("SEARCHING FOR: show_sent_payment_requests")
    print("="*80)
    
    target_api_idx = None
    for idx, api_node in enumerate(graph.nodes.get('api', [])):
        if api_node.attributes['api_name'] == 'show_sent_payment_requests':
            target_api_idx = idx
            break
    
    if target_api_idx is None:
        print("API not found!")
        return
    
    print(f"Found at index: {target_api_idx}")
    print()
    
    # Get detailed information
    details = loader.get_api_details(target_api_idx)
    
    print("="*80)
    print("API DETAILS")
    print("="*80)
    print(f"API Name: {details['api']['api_name']}")
    print(f"App: {details['api']['app_name']}")
    print(f"Method: {details['api']['method']}")
    print(f"Path: {details['api']['path']}")
    print(f"Description: {details['api']['description']}")
    print()
    
    print("-"*80)
    print(f"INPUT PARAMETERS ({len(details['input_parameters'])})")
    print("-"*80)
    for i, param in enumerate(details['input_parameters'], 1):
        req = "REQUIRED" if param['required'] else "OPTIONAL"
        print(f"{i}. {param['name']}")
        print(f"   Type: {param['type']}")
        print(f"   Required: {req}")
        if param['description']:
            print(f"   Description: {param['description']}")
        if param['constraints']:
            print(f"   Constraints: {param['constraints']}")
        print()
    
    print("-"*80)
    print(f"OUTPUT PARAMETERS ({len(details['output_parameters'])})")
    print("-"*80)
    print("(These are from the SUCCESS response - parsed from list of JSON objects)")
    print()
    for i, param in enumerate(details['output_parameters'], 1):
        print(f"{i}. {param['name']}")
        print(f"   Type: {param['type']}")
        print(f"   Source: {param['source']}")
        print()
    
    print("-"*80)
    print(f"RESPONSE STATES ({len(details['states'])})")
    print("-"*80)
    for i, state in enumerate(details['states'], 1):
        status = "[SUCCESS]" if state['is_success_status'] else "[FAILURE]"
        print(f"{i}. {status} {state['description']}")
    print()
    
    # Show graph structure for this API
    print("="*80)
    print("GRAPH STRUCTURE FOR THIS API")
    print("="*80)
    print()
    print(f"[API Node {target_api_idx}] show_sent_payment_requests")
    print("  |")
    print("  +-- INPUT PARAMETERS (has_input_param edges):")
    for param in details['input_parameters']:
        print(f"  |   +-- {param['name']} ({param['type']})")
    print("  |")
    print("  +-- OUTPUT PARAMETERS (has_output_param edges):")
    for i, param in enumerate(details['output_parameters']):
        if i < 10:  # Show first 10
            print(f"  |   +-- {param['name']} ({param['type']})")
    if len(details['output_parameters']) > 10:
        print(f"  |   +-- ... and {len(details['output_parameters']) - 10} more")
    print("  |")
    print("  +-- RESPONSE STATES (returns_state edges):")
    for state in details['states']:
        status = "[SUCCESS]" if state['is_success_status'] else "[FAILURE]"
        print(f"      +-- {status}")
    print()
    
    # Build PyTorch Geometric graph
    print("="*80)
    print("PYTORCH GEOMETRIC HETERODATA")
    print("="*80)
    hetero_data = graph.build_pytorch_geometric_graph()
    print(hetero_data)
    print()
    
    return graph, loader


if __name__ == "__main__":
    test_venmo_payment_requests()


