import csv
import random
import html
from collections import defaultdict
from pathlib import Path

random.seed(42)

with open("data/references/clean_manifest.csv", newline="") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(list)

for row in rows:
    groups[row["label"]].append(row)

output = Path("data/references/review_gallery.html")

parts = [
    "<html><head><title>Skin Dataset Review</title>",
    """<style>
    body{font-family:Arial;margin:25px;background:#f5f5f5}
    .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}
    .card{background:white;padding:10px;border-radius:8px}
    img{width:100%;height:180px;object-fit:contain}
    h2{margin-top:35px}
    small{overflow-wrap:anywhere}
    </style></head><body>""",
    "<h1>Facial Skin Dataset Review</h1>"
]

for label, images in groups.items():
    sample = random.sample(images, min(20, len(images)))

    parts.append(f"<h2>{html.escape(label)} ({len(images)} total)</h2>")
    parts.append('<div class="grid">')

    for row in sample:
        uri = Path(row["path"]).resolve().as_uri()
        parts.append(
            f'<div class="card"><img src="{uri}">'
            f'<small>{html.escape(Path(row["path"]).name)}</small></div>'
        )

    parts.append("</div>")

parts.append("</body></html>")

output.write_text("\n".join(parts), encoding="utf-8")

print("Gallery created:", output)
print("Classes reviewed:", len(groups))
print("Images displayed:", sum(min(20, len(v)) for v in groups.values()))
