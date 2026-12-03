import csv
from collections import Counter

SOURCE = "data/references/validated_manifest.csv"
OUTPUT = "data/references/clean_manifest.csv"

mapping = {
    "acne": "acne",
    "comedonal_acne": "acne",
    "cystic_acne": "acne",
    "pigmentation": "pigmentation",
    "rosacea": "rosacea",
    "perioral_dermatitis": "perioral_dermatitis"
}

seen = set()
records = []
counts = Counter()
conflicts = 0

with open(SOURCE, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Identify duplicate hashes with conflicting labels
hash_labels = {}

for row in rows:
    label = mapping.get(row["label"])
    if label:
        hash_labels.setdefault(row["md5"], set()).add(label)

conflicting_hashes = {
    h for h, labels in hash_labels.items() if len(labels) > 1
}

for row in rows:
    label = mapping.get(row["label"])

    if not label:
        continue

    digest = row["md5"]

    if digest in conflicting_hashes:
        conflicts += 1
        continue

    if digest in seen:
        continue

    seen.add(digest)

    records.append({
        "path": row["path"],
        "label": label,
        "md5": digest
    })

    counts[label] += 1

with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["path", "label", "md5"]
    )
    writer.writeheader()
    writer.writerows(records)

print("\n===== CLEAN DATASET =====")

for label, count in counts.most_common():
    print(f"{label}: {count}")

print("\nTotal usable candidates:", len(records))
print("Conflicting duplicate records excluded:", conflicts)
print("Saved:", OUTPUT)
