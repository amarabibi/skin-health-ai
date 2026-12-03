import os
import csv
import hashlib
from collections import Counter, defaultdict

ROOT = "data/raw/acne/Acne"
OUTPUT = "data/references"

counts = Counter()
hashes = defaultdict(list)
records = []

for root, dirs, files in os.walk(ROOT):
    for filename in files:

        path = os.path.join(root, filename)

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        ):
            continue

        name = filename.lower()

        if "cystic" in name:
            label = "cystic_acne"
        elif "comedo" in name or "comedone" in name:
            label = "comedonal_acne"
        elif "acne" in name:
            label = "acne"
        elif "pigmentation" in name:
            label = "pigmentation"
        elif "rosacea" in name:
            label = "rosacea"
        elif "perioral" in name:
            label = "perioral_dermatitis"
        elif "hidradenitis" in name:
            label = "hidradenitis"
        else:
            label = "unknown"

        counts[label] += 1

        digest = hashlib.md5(open(path, "rb").read()).hexdigest()
        hashes[digest].append(path)

        records.append({
            "filename": filename,
            "path": path,
            "label": label,
            "md5": digest
        })

os.makedirs(OUTPUT, exist_ok=True)

with open(f"{OUTPUT}/validated_manifest.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

duplicates = {
    digest: paths
    for digest, paths in hashes.items()
    if len(paths) > 1
}

print("\n===== CORRECTED CLASS DISTRIBUTION =====")

for label, count in counts.most_common():
    print(f"{label}: {count}")

print("\nTotal images:", len(records))
print("Duplicate groups:", len(duplicates))
print("Duplicate files:", sum(len(v)-1 for v in duplicates.values()))
print("\nSaved: data/references/validated_manifest.csv")
