# Car Brand Image Classifier (PyTorch & ResNet50)

An end-to-end computer vision project that classifies car brands from images using transfer learning with **ResNet50**, built and trained locally on Apple Silicon (`mps`) in Jupyter Notebook.

## Pipeline Overview
- **Data Cleaning & Standardization:** Removed corrupt files, converted images to RGB, and applied aspect-ratio padding (`224×224`).
- **Imbalance Handling:** Computed balanced class weights on the training set only (preventing data leakage) with a stratified **70 / 15 / 15** train/validation/test split.
- **Augmentation & Normalization:** Applied ImageNet normalization and training-only augmentations (horizontal flips, rotation, color jitter).
- **Two-Stage Transfer Learning (ResNet50):**
  - *Stage 1 (Frozen Backbone):* ~24% validation accuracy warming up the classification head.
  - *Stage 2 (Fine-Tuning `layer4` + `fc`):* ~40% validation accuracy with differential learning rates, `ReduceLROnPlateau`, and early stopping.
- **Evaluation:** Classification report, confusion matrix, and real-world inference testing on unseen car photos.

## Current Results & Key Takeaway
- **Training Accuracy:** ~93.1% | **Validation Accuracy:** ~39.4% (best checkpoint restored at Epoch 7)
- The wide train/validation gap is a clear case of **overfitting**—driven by fine-grained visual similarity across sedans at `224×224` and limited samples per class.

## Files Included
- `Car Brands.ipynb` — Full data preprocessing, training, evaluation, and inference notebook.
- `class_labels.json` — Index-to-brand label mapping.

*(Raw Kaggle dataset and trained `.pth` model weights are excluded due to GitHub file size limits.)*

## Next Improvements
- Add stronger regularization (`RandomResizedCrop`, higher dropout, `weight_decay`).
- Focus on the top 10–15 brands with the most images to improve generalization.

## License
MIT License
