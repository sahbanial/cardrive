# Road Hazard (Android prototype)

Detects people, bikes and vehicles in the driving path with RF-DETR Nano (ONNX), fully on the phone.

**Prototype only. It misses hazards. Do not rely on it while driving.**

## Install
Download `road-hazard.apk` from the newest entry under Releases (Android 8+, 64-bit).
Builds are signed with a temporary debug key, so uninstall the old version before installing a new one.

## Build it yourself
1. `pip install "rfdetr[onnx]" onnxruntime`, then `python scripts/export_model.py`
2. Open this folder in Android Studio and press Run.

## Potholes and speed bumps
The "Train pothole model" action trains a second model on GitHub, publishes `pothole.onnx`
with its test results under Releases, then builds a new APK that includes it.
It needs the repository secret `ROBOFLOW_API_KEY`.

Images: [Pothole and Speed Breaker Dataset-400B](https://universe.roboflow.com/cse400b/pothole-and-speed-breaker-dataset-400b) by CSE400B, CC BY 4.0.

## Files
- `HazardRules.kt`: danger rules and the yellow driving zone
- `ModelIo.kt`, `Detector.kt`: model input, output and inference
- `road_hazard.py`: desktop version that uses the Roboflow API
- `export_onnx.ipynb`: Colab notebook to export and compare models

Every push to `main` builds and publishes a new APK.
