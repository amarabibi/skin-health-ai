# AI-Based Comprehensive Facial Skin Analysis and Lifestyle-Associated Health Assessment

An educational deep-learning project for analyzing visible facial skin features from user-provided images and combining those observations with a lifestyle and skin-history questionnaire.

> **Important:** This project is for academic and educational use only. It is not a medical device and does not diagnose acne, rosacea, hormonal disorders, nutritional deficiencies, or any other disease. Image-based outputs describe visible features only. Questionnaire responses provide self-reported context and must not be interpreted as proof of a cause or diagnosis. Users with persistent, painful, worsening, or concerning symptoms should consult a qualified healthcare professional.

## Project goals

The project aims to explore computer-vision methods for:

- Detecting and classifying visible acne lesions.
- Estimating acne severity using clearly defined image-based criteria.
- Exploring visible features such as pigmentation, redness, wrinkles, and skin texture where suitable labelled datasets are available.
- Visualizing model attention with explainable-AI techniques such as Grad-CAM.
- Collecting optional lifestyle and skin-history responses and presenting them separately from image-derived findings.
- Building an interactive demonstration with Streamlit.

## Technology

- **Language:** Python
- **Deep learning:** PyTorch
- **Object detection:** Ultralytics YOLO
- **Image processing:** OpenCV
- **Explainability:** Grad-CAM
- **Application:** Streamlit
- **Training environment:** Google Colab (GPU where available)
- **Version control:** Git and GitHub

The final model choices will depend on dataset suitability, licensing, label quality, compute limits, and evaluation results.

## Workflow

1. Review candidate datasets, their labels, licenses, and demographic coverage.
2. Define supported tasks and annotation categories.
3. Prepare and split data into training, validation, and test sets, avoiding data leakage.
4. Train and evaluate baseline image-classification and/or detection models.
5. Compare models using appropriate metrics, including precision, recall, F1-score, confusion matrices, and detection metrics where applicable.
6. Assess performance across relevant image and skin-tone groups when the dataset supports it.
7. Add explainability visualizations and document their limitations.
8. Integrate a questionnaire that reports self-described factors without claiming causation.
9. Build the Streamlit demonstration and document limitations.

## Repository structure

```text
skin-health-ai/
├── app/
│   ├── app.py
│   ├── image_analysis.py
│   ├── questionnaire.py
│   └── report.py
├── configs/
├── data/
│   ├── README.md
│   └── .gitkeep
├── models/
│   └── README.md
├── notebooks/
├── src/
│   ├── data/
│   ├── training/
│   ├── evaluation/
│   └── explainability/
├── tests/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

This structure is a starting plan and may change as the project develops. Datasets, user photographs, trained weights, and other large or sensitive files should not be committed to the repository unless their licenses and privacy implications have been checked.

## Data and privacy principles

- Use datasets only in accordance with their licenses and terms.
- Do not upload identifiable facial photographs without informed permission.
- Avoid committing personal images, questionnaire responses, credentials, API keys, or private data.
- Keep raw data and model artifacts out of Git unless there is a clear, justified reason.
- Document dataset limitations, class imbalance, and possible demographic bias.

## Getting started

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install dependencies after the project requirements have been finalized:

```bash
pip install -r requirements.txt
```

Training notebooks will be designed to run in Google Colab where GPU acceleration is available. The application will be runnable locally once its dependencies and trained model artifacts are in place.

## Current status

**Stage:** Repository initialized; project planning and dataset review are next.

No model has been trained and no diagnostic performance is claimed at this stage.


## Project contributors

- **Amara Bibi**
- **Marium**

## Academic project

This repository is being developed as a Deep Learning course project. Methods, datasets, experiments, metrics, and limitations will be documented as implementation progresses.
