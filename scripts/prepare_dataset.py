import csv
import random
from collections import Counter

SOURCE = "/home/amara-bibi/Downloads/fitzpatrick17k-main/fitzpatrick17k.csv"
OUTPUT = "data/references"

random.seed(42)

with open(SOURCE, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Remove duplicate image records
unique = {}
for row in rows:
    unique[row["md5hash"]] = row

rows = list(unique.values())

# Separate acne and comparison candidates
acne = [
    r for r in rows
    if "acne" in r["label"].lower()
]

non_acne = [
    r for r in rows
    if "acne" not in r["label"].lower()
]

# Balance candidate metadata
sample_size = min(len(acne), len(non_acne), 518)

random.shuffle(acne)
random.shuffle(non_acne)

selected = []

for row in acne[:sample_size]:
    selected.append({**row, "target": "acne"})

for row in non_acne[:sample_size]:
    selected.append({**row, "target": "other_skin_condition"})

random.shuffle(selected)

# Save candidate manifest
fields = list(selected[0].keys())

with open(f"{OUTPUT}/experiment_manifest.csv", "w",
          newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(selected)

# Save category statistics
counts = Counter(r["label"] for r in rows)

with open(f"{OUTPUT}/dataset_statistics.txt", "w") as f:
    f.write(f"Unique records: {len(rows)}\n")
    f.write(f"Acne candidates: {len(acne)}\n")
    f.write(f"Comparison candidates: {len(non_acne)}\n")
    f.write(f"Selected per class: {sample_size}\n\n")
    f.write("Most common labels:\n")

    for label, count in counts.most_common(30):
        f.write(f"{label}: {count}\n")

print("DATASET PREPARATION COMPLETE")
print("Acne candidates:", sample_size)
print("Comparison candidates:", sample_size)
print("Total candidates:", len(selected))
print("Manifest: data/references/experiment_manifest.csv")
