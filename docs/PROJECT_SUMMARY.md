# Skin Health AI — Project Summary

## Project contributors

- Amara Bibi
- Marium

## Project overview

An academic deep-learning prototype exploring image-based classification of facial skin images using a custom convolutional neural network (CNN).

## Reported experimental results

- Dataset records used: 1,388
- Classes: acne, pigmentation, rosacea, and perioral dermatitis
- Training / validation / test split: 971 / 208 / 209
- Test accuracy: 54.07%
- Macro F1-score: 42.07%
- Weighted F1-score: 57.00%

## Implemented prototype features

- Local HTML dashboard
- Image upload and local CNN inference
- Four-class score display
- Training and evaluation visualizations
- Grad-CAM heatmap and overlay

## Limitations

The dataset is imbalanced and labels were provisionally derived from filenames rather than independently verified clinical annotations. The reported performance is experimental and should not be interpreted as clinical validation. Grad-CAM provides an approximate model explanation, not a diagnosis or proof of causation.

This project is for educational use only and is not a medical diagnostic system.
