import os
import json

OUTPUT = []

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

input_file = os.path.join(BASE_DIR, "dataset", "train.json")
output_file = os.path.join(BASE_DIR, "dataset", "formatted.json")

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Loaded {len(data)} conversations")

for conversation in data:

    messages = conversation["messages"]

    text = ""

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        text += f"<|{role}|>\n{content}\n"

    OUTPUT.append({"text": text})

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(OUTPUT, f, indent=4, ensure_ascii=False)

print("Preprocessing completed successfully!")