#!/usr/bin/env python3
import json

input_file = "graph retriever/færdige grapher/kildeskatteloven_ENHANCED_RELATIONS.json"
output_file = "graph retriever/færdige grapher/kildeskatteloven_UNIFIED_V8.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

for entity in data["entities"]:
    if "version_metadata" in entity:
        del entity["version_metadata"]

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print("✅ Kildeskatteloven cleanup complete!") 