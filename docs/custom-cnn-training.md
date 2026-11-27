# Custom CNN training

## Run

From the repository root, activate the Python environment and ensure requirements.txt is installed. Run:

    python -m ml.training.train_custom_cnn

The command reads the saved preprocessing configuration, class mapping, and train/validation/test manifests. It verifies that class indices, image dimensions, normalization, source files, and hashes agree before fitting. Training uses the train split with augmentation; validation is unaugmented and controls the best-model checkpoint and callbacks. The held-out test split is checked for duplicate leakage and recorded in model metadata, but is not used for fitting or validation.

Override paths or hyperparameters with:

    python -m ml.training.train_custom_cnn --config ml/config/cnn_training.json --split-dir dataset/splits --artifact-dir artifacts/models/custom_cnn

## Model

The configurable model is trained from scratch. Each convolution block applies Conv2D, BatchNormalization, ReLU, and MaxPooling2D, followed by GlobalAveragePooling2D, a dense feature layer, dropout, and six-way softmax. Sparse integer labels use sparse categorical crossentropy. Adam is the configured initial optimizer.

Hyperparameters are centralized in ml/config/cnn_training.json. The initial configuration uses a 224 by 224 RGB input, four convolution blocks with 16/32/64/128 filters, a 128-unit dense layer, 0.4 dropout, batch size 32, learning rate 0.001, and a maximum of 12 epochs. Early stopping and ReduceLROnPlateau monitor validation loss. Augmentation values are in the same configuration and apply only to the training dataset.

The loader calls the shared Pillow preprocess_image function for every split, so EXIF handling, RGB conversion, resizing, and zero-to-one scaling match inference preprocessing. Images are decoded as needed through a bounded tf.data pipeline; full image arrays are not copied into memory.

## Artifacts

The run writes into artifacts/models/custom_cnn:

- best_validation_model.h5: best checkpoint by validation loss.
- final_model.h5: model state after the final completed epoch.
- training_history.json and training_history.csv: metrics returned by Keras and recorded learning rates.
- training_curves.png: real training/validation accuracy, loss, and learning-rate curves.
- model_config.json, class_mapping.json, and model_summary.txt: architecture and label metadata.
- prediction_smoke_check.json: one prediction from the reloaded best checkpoint on a real validation image.

These generated model files are ignored by Git. No test-set score is produced in this phase.

## Reproducibility and limits

The configured seed is applied to Python, NumPy, TensorFlow, shuffle, and augmentation. Parallel image decoding is configurable. TensorFlow may still use nondeterministic low-level CPU/GPU operations on some builds, so the seed makes the training setup repeatable but does not guarantee bit-identical weights across hardware and runtime versions.
