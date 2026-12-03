# Skin Health AI — Final Project Summary

## Project contributors
- **Amara Bibi**
- **Marium**

## Project purpose
An academic deep-learning prototype for exploring image-based classification of facial-skin photographs into four dataset-derived categories: acne, pigmentation, rosacea, and perioral dermatitis.

## Implemented system
- Custom convolutional neural network implemented with PyTorch.
- Dataset audit, validation, duplicate checking, and clean-manifest scripts.
- Training, validation, and held-out test workflow.
- Local HTML dashboard with image upload.
- Python HTTP inference server.
- Four-class score output.
- Grad-CAM activation heatmap and overlay.
- Training curves, confusion matrix, and classification reports.

## Dataset used in the reported experiment
| Class | Images |
|---|---:|
| Acne | 370 |
| Pigmentation | 914 |
| Rosacea | 52 |
| Perioral dermatitis | 52 |
| **Total** | **1,388** |

The dataset is strongly imbalanced. Labels were provisionally inferred from filenames and are not represented as dermatologist-confirmed annotations.

## Reported experimental results
| Metric | Result |
|---|---:|
| Test accuracy | 54.07% |
| Macro F1-score | 42.07% |
| Weighted F1-score | 57.00% |
| Train / validation / test records | 971 / 208 / 209 |
| Trainable parameters | 340,676 |
| Training epochs | 15 |

These values describe the reported experimental run and are not a claim of clinical performance.

## Run locally
1. Install dependencies from `requirements.txt` using a compatible Python environment and the appropriate PyTorch build.
2. Place the local dataset manifest at `data/references/clean_manifest.csv` and ensure its image paths exist.
3. Train with `python scripts/train_custom_cnn.py`, or place the existing trained checkpoint at `outputs/checkpoints/best_custom_cnn.pth`.
4. Run `python scripts/preflight_check.py` to inspect local prerequisites.
5. Start the dashboard server with `python scripts/web_server.py`.
6. Open `http://127.0.0.1:8000/presentation/index.html`.

The dataset and checkpoint are intentionally not committed to GitHub. The server binds to localhost and is intended for offline demonstration on the same computer.

## Limitations and responsible use
- The classes and labels are provisional and may contain label noise.
- The class distribution is substantially imbalanced.
- The reported accuracy and F1 scores are modest and require independent reproduction.
- No external validation, clinical validation, or fairness evaluation is claimed.
- Grad-CAM is an approximate visualization of model sensitivity, not a causal explanation or diagnosis.
- The software is an educational prototype only and must not be used for medical decisions.

## Future work
- Verify labels and dataset licensing.
- Improve class balance and evaluate robust split strategies.
- Repeat experiments and report uncertainty.
- Validate on independent datasets and assess performance across relevant skin-tone groups.
- Improve reproducibility, tests, and model packaging.
