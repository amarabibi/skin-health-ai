import csv
import urllib.request
import urllib.error
from collections import Counter

path = "data/references/experiment_manifest.csv"

with open(path, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Six acne and six comparison images
acne = [r for r in rows if r["target"] == "acne"][:6]
other = [r for r in rows if r["target"] == "other_skin_condition"][:6]

sample = acne + other

counts = Counter()

for i, row in enumerate(sample, 1):
    url = row["url"]

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urllib.request.urlopen(req, timeout=10) as response:
            content = response.read(32)
            status = response.status
            content_type = response.headers.get("Content-Type", "")

            if content.startswith(b"\xff\xd8\xff"):
                image_type = "JPEG"
            elif content.startswith(b"\x89PNG"):
                image_type = "PNG"
            elif content.startswith(b"RIFF") and content[8:12] == b"WEBP":
                image_type = "WEBP"
            else:
                image_type = "UNKNOWN"

            result = "VALID" if image_type != "UNKNOWN" else "NOT_IMAGE"

            print(
                f"{i}/12 | {row['target']} | "
                f"{status} | {image_type} | {content_type} | {result}"
            )

    except Exception as e:
        result = "FAILED"
        print(f"{i}/12 | {row['target']} | {type(e).__name__}: {e}")

    counts[result] += 1

print("\n===== FINAL RESULTS =====")
for key, value in counts.items():
    print(key, value)
