# MobileNetV2, evaluation, and prediction

## Train MobileNetV2

After Phase 2 dataset preparation, run from the repository root:

    python -m ml.training.train_mobilenet_v2

The configured run loads MobileNetV2 with ImageNet weights, trains a six-class head with a frozen backbone, then fine-tunes the selected upper backbone layers. BatchNormalization layers remain frozen. The shared Pillow loader converts to RGB, resizes from the unchanged manifests to 224 by 224, and uses MobileNetV2 preprocessing to scale pixels into [-1, 1]. Training-only augmentation uses that same numeric range. Validation controls early stopping and checkpoint selection; the test split is checked for leakage but not used by training.

Hyperparameters and stage callbacks are centralized in ml/config/mobilenet_v2_training.json. The command writes checkpoints, stage and combined histories, a training plot, model configuration, class mapping, summary, and a validation prediction check under artifacts/models/mobilenet_v2.

## Evaluate and select

After both trained models exist, run:

    python -m ml.evaluation.evaluate_models

This evaluates the custom CNN best-validation checkpoint and MobileNetV2 best-validation checkpoint on the same dataset/splits/test.csv manifest. It reports accuracy, macro and weighted precision/recall/F1, per-class metrics, confusion matrices, measured end-to-end time, throughput, and on-disk model size. It writes artifacts/evaluation/model_comparison.json, model_comparison.md, and two confusion-matrix plots. Model selection uses test accuracy, then macro F1, then lower measured latency. The generated artifacts/models/selected_model.json captures the selected model path, class mapping, input size, and normalization for inference. No per-epoch or test metric is embedded in source code.

## Prediction API

Use ml.inference.prediction_engine.PredictionEngine after evaluation:

    engine = PredictionEngine()
    result = engine.predict_image("path/to/vehicle.jpg")
    results = engine.predict_batch(["one.jpg", "two.jpg"])

Each successful result contains the predicted class, confidence scores for all mapped classes, top three classes, preprocessing time, and model inference time. Batch calls run valid inputs in one model call; invalid entries return an error at their input index without hiding successful predictions. Single-image calls raise PredictionError for invalid images. Missing config, model, or mapping files produce explicit errors.

## Test boundary

Automated tests cover MobileNetV2 output shapes and fine-tuning layer selection, model loading, batch/error handling, and prediction output. An integration test predicts on the first real row in the existing held-out test manifest for both trained models. Evaluation is the only phase that uses test labels, for the requested final model comparison; training and checkpoint selection use only train and validation.
