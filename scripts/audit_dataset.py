import os
import re
import csv
from collections import Counter

ROOT = "data/raw/acne/Acne"

categories = {
    "acne_cystic": ["cystic"],
    "acne_comedonal": ["comedone", "comedonal"],
    "acne_general": ["acne"],
    "pigmentation": ["pigmentation", "dark_spot"],
    "perioral_dermatitis": ["perioral"],
    "hidradenitis": ["hidradenitis"],
    "rosacea": ["rosacea"],
    "eczema": ["eczema"],
    "other": []
}

counts = Counter()
records = []
unknown = []

for root, dirs, files in os.walk(ROOT):
    for filename in files:
        name = filename.lower()
        if not name.endswith((".jpg", ".jpeg", ".png", ".webp", ".ashx")):
            continue

        category = "unknown"

        for label, keywords in categories.items():
            if keywords and any(word in name for word in keywords):
                category = label
                break

        counts[category] += 1

        records.append({
            "filename": filename,
            "path": os.path.join(root, filename),
            "provisional_category": category
        })

        if category == "unknown":
            unknown.append(filename)

os.makedirs("data/references", exist_ok=True)

with open("data/references/image_audit.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["filename", "path", "provisional_category"]
    )
    writer.writeheader()
    writer.writerows(records)

print("\n========== DATASET AUDIT ==========")

for category, count in counts.most_common():
    print(f"{category}: {count}")

print("\nTOTAL:", len(records))
print("UNKNOWN LABELS:", len(unknown))

print("\nUNKNOWN EXAMPLES:")
for name in unknown[:20]:
    print(name)

print("\nSaved: data/references/image_audit.csv")
