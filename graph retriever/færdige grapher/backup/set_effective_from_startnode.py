import json

files = [
    ("ligningsloven_UNIFIED_V8_FINAL_AFSNIT_COMPATIBLE.json", "2016-09-01"),
    ("kildeskatteloven_UNIFIED_V8_BIDIRECTIONAL.json", "2016-01-29")
]

for filename, date in files:
    with open(filename, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "entities" in data and len(data["entities"]) > 0:
        data["entities"][0]["effective_from"] = date
        print(f"Sat effective_from={date} på startnoden i {filename}")
    else:
        print(f"Ingen entities fundet i {filename}")
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
print("Færdig.") 