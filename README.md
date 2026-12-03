# Skin Health AI
### Deep Learning–Based Facial Skin Image Classification and Explainability

An academic prototype that uses a custom Convolutional Neural Network (CNN) to classify facial-skin images into four dataset categories and provides a local browser interface with Grad-CAM visual explanations.

> **Research and safety notice:** This is an educational research prototype, not a medical device. It does not diagnose skin disease or replace assessment by a qualified healthcare professional. Predictions and Grad-CAM maps are experimental outputs and must not be used to make medical decisions.

## Project contributors

- **Amara Bibi**
- **Marium**

## Project overview

The project explores image classification with PyTorch and a custom CNN. It includes dataset preparation scripts, model training and evaluation, an offline HTML dashboard, local image inference, and approximate Grad-CAM visualizations.

### Implemented features

- Four-category image classification: acne, pigmentation, rosacea, and perioral dermatitis.
- Custom CNN training and evaluation.
- Training-history and confusion-matrix visualizations.
- Local HTML dashboard with image upload.
- Local Python HTTP server for inference (no Streamlit dependency for the current interface).
- Per-class model scores.
- Grad-CAM activation heatmap and overlay.
- Dataset audit and manifest-generation scripts.

## Dataset

The curated manifest used in the reported Custom CNN experiment contains **1,388 image records**:

| Dataset label | Images | Approx. share |
|---|---:|---:|
| Acne | 370 | 26.66% |
| Pigmentation | 914 | 65.85% |
| Rosacea | 52 | 3.75% |
| Perioral dermatitis | 52 | 3.75% |
| **Total** | **1,388** | **100%** |

The class distribution is highly imbalanced. The labels were provisionally derived from dataset filenames and have not been established as dermatologist-verified ground truth. Dataset provenance, usage terms, annotation quality, and demographic coverage should be reviewed before any further research use.

Raw images and trained model weights are not included in this Git repository. Place the dataset and checkpoint locally as described below; do not commit identifiable facial photographs or private data.

## Model and training

The reported experiment uses a custom CNN implemented in PyTorch.

| Setting | Value |
|---|---|
| Input size | 160 × 160 pixels |
| Trainable parameters | 340,676 |
| Training / validation / test | 971 / 208 / 209 images |
| Training epochs | 15 |
| Runtime used for reported experiment | CPU |

The network uses convolutional blocks with batch normalization, ReLU activations and max pooling, followed by adaptive average pooling and fully connected classification layers.

## Experimental results

The held-out test results reported by the training run are:

| Metric | Result |
|---|---:|
| Test accuracy | **54.07%** |
| Macro F1-score | **42.07%** |
| Weighted F1-score | **57.00%** |

Class-wise results from that run:

| Class | Precision | Recall | F1-score | Test support |
|---|---:|---:|---:|---:|
| Acne | 0.35 | 0.50 | 0.41 | 56 |
| Perioral dermatitis | 0.11 | 0.25 | 0.15 | 8 |
| Pigmentation | 0.83 | 0.56 | 0.67 | 137 |
| Rosacea | 0.32 | 0.75 | 0.44 | 8 |

These are results from one experimental run, not evidence of clinical performance. The small minority-class test supports and class imbalance make the class-wise metrics uncertain. Further validation on independently collected, appropriately labelled data is required.

## Explainability: Grad-CAM

The local prediction server generates a Grad-CAM activation heatmap and an overlay for an uploaded image. Grad-CAM is an approximate visualization of image regions that influenced a model score. It does not establish that a highlighted region contains a lesion, explain biological causation, or validate the prediction.

## Repository layout

```text
skin-health-ai/
├── app/                         # Application components, if present
├── configs/                     # Configuration files
├── data/
│   └── references/              # Dataset manifests and audit metadata
├── docs/
│   ├── terminal_history/
│   └── PROJECT_SUMMARY.md
├── models/                      # Model documentation
├── outputs/
│   ├── graphs/                  # Training curves
│   ├── confusion_matrices/      # Evaluation plots
│   └── reports/                 # Metrics and training history
├── presentation/
│   └── index.html               # Browser dashboard
├── scripts/
│   ├── audit_dataset.py
│   ├── build_clean_manifest.py
│   ├── train_custom_cnn.py
│   ├── train_mobilenet.py
│   ├── predict.py
│   ├── visualize_prediction.py
│   └── web_server.py
├── tests/
├── requirements.txt
└── README.md
```

Some directories and scripts may evolve as development continues. Large datasets, private images, virtual environments, and model checkpoint files are intentionally kept outside version control.

## Run the offline dashboard

### Prerequisites

- Python environment with the project's PyTorch, torchvision, NumPy and Pillow dependencies installed.
- The trained checkpoint at `outputs/checkpoints/best_custom_cnn.pth`.
- The dashboard file at `presentation/index.html`.

The current server binds to `127.0.0.1:8000), so it is intended for use on the same computer.

### Check prerequisites

From the repository root, activate the environment that contains the required packages and run:

\`\`\`bash
python scripts/preflight_check.py
\`\`\`

The preflight script checks the Python packages and essential project files. It also reports whether the local dataset manifest and trained checkpoint are present.

### Start

From the repository root, activate the environment that contains the required packages, then run:

```bash
python scripts/web_server.py
```

Open this address in a browser:

```text
http://127.0.0.1:8000/presentation/index.html
```

Upload an image through the dashboard to request a local prediction and Grad-CAM visualization. Stop the server with `Ctrl+C`.

The server expects the checkpoint at:

```text
outputs/checkpoints/best_custom_cnn.pth
```

The checkpoint is not stored in this repository. Keep a trusted local copy alongside the project before starting the server.

## Training and evaluation

Install the dependencies listed in \`requirements.txt\` in a suitable Python environment. Choose the CPU or accelerator-specific PyTorch build appropriate for your machine using the official PyTorch installation selector. The project was demonstrated on CPU.

The main training script is:

```bash
python scripts/train_custom_cnn.py
```

It expects the dataset manifest and image paths configured by the script to be available locally. Review the script and dataset paths before running; training again may overwrite or create new output artifacts.

Useful outputs include:

- `outputs/graphs/training_curves.png`
- `outputs/confusion_matrices/custom_cnn_cm.png`
- `outputs/reports/classification_report.txt`
- `outputs/reports/results.json`
- `outputs/reports/training_history.csv`

## Privacy, ethics and limitations

- Use images only when you have the right to use them and appropriate permission.
- Avoid uploading identifiable photographs to public repositories or sharing them without consent.
- Do not commit credentials, private questionnaire responses, or personal images.
- Dataset labels are provisional and may contain noise.
- The dataset is imbalanced, especially for rosacea and perioral dermatitis.
- The reported test performance is modest and has not been independently reproduced.
- No clinical validation, prospective evaluation, or fairness validation is claimed.
- Grad-CAM is an approximate model-interpretation aid, not a medical explanation.

## Future work

1. Verify labels with qualified annotators and document dataset licensing.
2. Improve class balance and evaluate leakage-resistant data splits.
3. Compare models using repeated experiments and confidence intervals.
4. Evaluate performance across relevant skin-tone and image-quality groups where suitable data and labels are available.
5. Test on an independent external dataset.
6. Improve reproducibility, model packaging, and technical documentation.

## Academic project

This repository contains the code and selected experimental artifacts for an academic deep-learning project developed by **Amara Bibi and Marium**.
