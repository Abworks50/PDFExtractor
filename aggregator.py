import json
import os

# --- Configuration ---
HIERARCHY_FILE = "file_hierarchy.json"

# Input 2: The folder of LLM outputs 
STRUCTURED_JSON_DIR = "structured_outputs"

# Output: The final combined file
FINAL_OUTPUT_FILE = "final_aggregated_output.json"

def build_final_tree(node, structured_dir):
    """
    A recursive function to build the final nested JSON.
    'node' is a node from the file_hierarchy.json.
    """
    
    # 1. Get the base information for this node
    pdf_filename = node.get("pdf_name")
    
    final_node = {
        "pdf_name": pdf_filename,
        "path": node.get("path"),
        "data": {},  
        "children": [] 
    }
    
    # 2. Load the corresponding structured data (tables/entities)
    json_filename = pdf_filename.rsplit('.', 1)[0] + ".json"
    structured_data_path = os.path.join(structured_dir, json_filename)

    if os.path.exists(structured_data_path):
        try:
            with open(structured_data_path, 'r') as f:
                llm_data = json.load(f)
            final_node["data"] = llm_data
        except Exception as e:
            print(f"Error loading {structured_data_path}: {e}")
            final_node["data"] = {"error": "Failed to load structured data"}
    else:
        print(f"Warning: No structured data found for {pdf_filename}")
        final_node["data"] = {"error": "Structured data file not found"}

    # 3. RECURSE: Build the data for all children
    if "children" in node:
        for child_node in node["children"]:
            final_child = build_final_tree(child_node, structured_dir)
            if final_child:
                final_node["children"].append(final_child)
                
    return final_node

# --- Main Aggregation Logic ---
print("\nStarting Phase 5: Aggregation...")

# 1. Load the the file hierarchy
try:
    with open(HIERARCHY_FILE, 'r') as f:
        hierarchy_root = json.load(f)
except FileNotFoundError:
    print(f"Error: {HIERARCHY_FILE} not found!")
    print("Please run the Phase 1 (PyMuPDF) script first.")
    exit()

# 2. Recursively build
print("Building final nested JSON...")
final_nested_json = build_final_tree(hierarchy_root, STRUCTURED_JSON_DIR)

# 3. Save the final
with open(FINAL_OUTPUT_FILE, 'w') as f:
    json.dump(final_nested_json, f, indent=2)

print(f"\nPhase 5: Aggregation Complete!")
print(f"Final output saved to: {FINAL_OUTPUT_FILE}")