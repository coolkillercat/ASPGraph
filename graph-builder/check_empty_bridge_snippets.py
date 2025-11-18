#!/usr/bin/env python3
"""
Script to scan through JSON files in parameter_edges directory and find edges
with empty bridge_snippet(s).
"""

import json
import os
from pathlib import Path
from collections import defaultdict

def check_edge_bridge_snippets(edge, task_id, edge_index):
    """Check if an edge has empty bridge_snippet(s)."""
    issues = []
    
    # Check for bridge_snippet (singular) - might exist in some files
    if 'bridge_snippet' in edge:
        bridge_snippet = edge['bridge_snippet']
        if not bridge_snippet or bridge_snippet.strip() == '':
            issues.append({
                'type': 'empty_bridge_snippet_singular',
                'field': 'bridge_snippet',
                'value': bridge_snippet
            })
    
    # Check for bridge_snippets (plural) - the standard field
    if 'bridge_snippets' in edge:
        bridge_snippets = edge['bridge_snippets']
        
        # Check if array is empty
        if not bridge_snippets or len(bridge_snippets) == 0:
            issues.append({
                'type': 'empty_bridge_snippets_array',
                'field': 'bridge_snippets',
                'value': bridge_snippets
            })
        else:
            # Check if any snippet in the array is empty
            empty_indices = []
            for idx, snippet in enumerate(bridge_snippets):
                if not snippet or (isinstance(snippet, str) and snippet.strip() == ''):
                    empty_indices.append(idx)
            
            if empty_indices:
                issues.append({
                    'type': 'empty_strings_in_bridge_snippets',
                    'field': 'bridge_snippets',
                    'empty_indices': empty_indices,
                    'value': bridge_snippets
                })
    else:
        # Field is missing entirely
        issues.append({
            'type': 'missing_bridge_snippets',
            'field': 'bridge_snippets',
            'value': None
        })
    
    return issues

def scan_parameter_edges_directory(directory_path):
    """Scan all JSON files in the parameter_edges directory."""
    directory = Path(directory_path)
    
    if not directory.exists():
        print(f"Error: Directory {directory_path} does not exist!")
        return
    
    json_files = sorted(directory.glob("*.json"))
    
    if not json_files:
        print(f"No JSON files found in {directory_path}")
        return
    
    print(f"Scanning {len(json_files)} JSON files in {directory_path}...\n")
    
    all_issues = []
    files_with_issues = defaultdict(list)
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            task_id = data.get('task_id', json_file.stem)
            edges = data.get('edges', [])
            
            for edge_index, edge in enumerate(edges):
                issues = check_edge_bridge_snippets(edge, task_id, edge_index)
                
                if issues:
                    edge_info = {
                        'task_id': task_id,
                        'edge_index': edge_index,
                        'src_meta': edge.get('src_meta', {}),
                        'dst': edge.get('dst', {}),
                        'cell_index': edge.get('cell_index', None),
                        'issues': issues
                    }
                    all_issues.append(edge_info)
                    files_with_issues[json_file.name].append(edge_info)
        
        except json.JSONDecodeError as e:
            print(f"Error parsing {json_file.name}: {e}")
        except Exception as e:
            print(f"Error processing {json_file.name}: {e}")
    
    # Print summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total files scanned: {len(json_files)}")
    print(f"Files with issues: {len(files_with_issues)}")
    print(f"Total edges with empty bridge_snippet(s): {len(all_issues)}")
    print()
    
    # Group issues by type
    issue_types = defaultdict(int)
    for edge_info in all_issues:
        for issue in edge_info['issues']:
            issue_types[issue['type']] += 1
    
    if issue_types:
        print("Issue breakdown by type:")
        for issue_type, count in sorted(issue_types.items()):
            print(f"  {issue_type}: {count}")
        print()
    
    # Print detailed results
    if all_issues:
        print("=" * 80)
        print("DETAILED RESULTS")
        print("=" * 80)
        
        for filename, edge_list in sorted(files_with_issues.items()):
            print(f"\nFile: {filename}")
            print("-" * 80)
            
            for edge_info in edge_list:
                print(f"\n  Edge #{edge_info['edge_index']} (cell_index: {edge_info['cell_index']})")
                print(f"    Source: {edge_info['src_meta'].get('app', 'N/A')}.{edge_info['src_meta'].get('api', 'N/A')}")
                print(f"    Destination: {edge_info['dst'].get('app', 'N/A')}.{edge_info['dst'].get('api', 'N/A')} (param: {edge_info['dst'].get('param', 'N/A')})")
                
                for issue in edge_info['issues']:
                    print(f"    Issue: {issue['type']}")
                    if issue['type'] == 'empty_strings_in_bridge_snippets':
                        print(f"      Empty snippet indices: {issue['empty_indices']}")
                        print(f"      bridge_snippets value: {issue['value']}")
                    else:
                        print(f"      Value: {issue['value']}")
    else:
        print("\n✓ No edges with empty bridge_snippet(s) found!")
    
    return all_issues, files_with_issues

if __name__ == "__main__":
    # Default to the parameter_edges directory
    script_dir = Path(__file__).parent
    parameter_edges_dir = script_dir / "cache" / "parameter_edges"
    
    scan_parameter_edges_directory(parameter_edges_dir)

