#!/usr/bin/env python3
"""Check whether the local Skin Health AI project is ready to run."""

from importlib.util import find_spec
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PACKAGES = {
    "torch": "PyTorch",
    "torchvision": "Torchvision",
    "numpy": "NumPy",
    "PIL": "Pillow",
}

REQUIRED_FILES = {
    "Dashboard": ROOT / "presentation" / "index.html",
    "Prediction server": ROOT / "scripts" / "web_server.py",
    "Prediction script": ROOT / "scripts" / "predict.py",
    "Training script": ROOT / "scripts" / "train_custom_cnn.py",
    "README": ROOT / "README.md",
}

OPTIONAL_LOCAL_FILES = {
    "Trained Custom CNN checkpoint": ROOT / "outputs" / "checkpoints" / "best_custom_cnn.pth",
    "Clean dataset manifest": ROOT / "data" / "references" / "clean_manifest.csv",
}

def main():
    failures = []

    print("SKIN HEALTH AI — PREFLIGHT CHECK")
    print("=" * 42)
    print("Python:", sys.version.split()[0])
    if sys.version_info < (3, 10):
        failures.append("Python 3.10 or newer is recommended.")

    print("\nRequired Python packages:")
    for module, label in REQUIRED_PACKAGES.items():
        available = find_spec(module) is not None
        print(f"  [{'OK' if available else 'MISSING'}] {label}")
        if not available:
            failures.append(f"Missing package: {label}")

    print("\nProject files:")
    for label, path in REQUIRED_FILES.items():
        available = path.is_file()
        print(f"  [{'OK' if available else 'MISSING'}] {label}: {path.relative_to(ROOT)}")
        if not available:
            failures.append(f"Missing project file: {path.relative_to(ROOT)}")

    print("\nLocal run assets:")
    for label, path in OPTIONAL_LOCAL_FILES.items():
        available = path.is_file()
        print(f"  [{'FOUND' if available else 'NOT FOUND'}] {label}: {path.relative_to(ROOT)}")

    print("\nResult:")
    if failures:
        print("Preflight FAILED:")
        for failure in failures:
            print(" -", failure)
        return 1

    if not (ROOT / "outputs/checkpoints/best_custom_cnn.pth").is_file():
        print("Source files and packages are present, but local inference cannot start until the trained checkpoint is placed at outputs/checkpoints/best_custom_cnn.pth.")
    else:
        print("Required source files and runtime packages are present.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
