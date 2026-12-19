# Yuhhhh — Native Windows Human Pose Viewer

Yuhhhh is a native C++17 Windows desktop app. It captures the desktop and draws a live full-body human pose skeleton.

- Native Win32 window; no Python runtime.
- YOLO26n pose model with 17 COCO human keypoints.
- Green connected bones and yellow joint dots for head, torso, arms, hips, knees and ankles.
- Separate worker thread for inference; UI painting stays responsive.
- ONNX Runtime inference with DirectML GPU acceleration when available and automatic CPU fallback.
- The model is bundled with the Actions ZIP and cached beside the executable.

## Download
Open GitHub Actions, select Build Native C++ Windows EXE, and download Yuhhhh-Native-Windows-x64. Extract the ZIP and double-click Yuhhhh.exe. Keep the ONNX file beside it.

## Local build
Install Visual Studio 2022 C++ tools, CMake, and vcpkg. Install the pinned OpenCV dependencies with the repository's `vcpkg.json`, then download and extract these NuGet packages into the repository root:
- `Microsoft.ML.OnnxRuntime.DirectML` version `1.24.4` into `onnxruntime/`
- `Microsoft.AI.DirectML` version `1.15.4` into `directml/`

Configure and build:
```powershell
cmake -S . -B build -A x64 -DCMAKE_TOOLCHAIN_FILE="C:/vcpkg/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows -DONNXRUNTIME_ROOT="$PWD/onnxruntime"
cmake --build build --config Release
```
The executable must ship beside `onnxruntime.dll`, `onnxruntime_providers_shared.dll` (when present), `DirectML.dll`, the OpenCV runtime DLLs, and the selected ONNX model. The GitHub Actions workflow assembles these into the ZIP automatically.
The app attempts ONNX Runtime DirectML on the default Windows GPU, then falls back to ONNX Runtime CPU if the GPU provider cannot initialize. DirectML requires a compatible DirectX 12 GPU and current drivers. Actual speed depends on the GPU, model, drivers, and workload; the app reports which provider started successfully. Screen analysis is visual-only and does not read game memory or inject input.

## Runtime files and licensing
The ZIP includes OpenCV runtime DLLs and the pretrained ONNX human-pose model; keep them beside Yuhhhh.exe. The model is distributed by a third-party Hugging Face repository and is based on Ultralytics YOLO26 pose weights. Review the model and Ultralytics licensing terms before redistribution or commercial use.


## Smooth tracking and optional precision module

The live pipeline uses separate screen-capture and inference workers. Inference runs through ONNX Runtime 1.24.4 with the DirectML execution provider attempted first; CPU is used if DirectML initialization fails. The session is configured for sequential execution and fixed-shape tensors for DirectML compatibility, and a warm-up inference is run before live frames. Inference always consumes the newest available frame rather than building a backlog, while the UI thread remains dedicated to painting. Pose boxes and joints are associated between frames and smoothed to reduce visual jitter. The overlay labels each tracked person with a small track number and confidence percentage.

The default model remains the lightweight YOLO26n pose model. For an optional higher-capacity model, open **Actions → Build Optional Precision Pose Module** and download the `Yuhhhh-Optional-Precision-Module` artifact. Copy `YuhhhhPosePrecision.dll` and `yolo26s-pose.onnx` into the same folder as `Yuhhhh.exe`, then restart the app. The EXE automatically detects and loads the DLL—no marker file or setting is needed. To switch back to the built-in default model, move or delete `YuhhhhPosePrecision.dll` and restart. The larger model may improve landmark quality in difficult scenes, but it uses more memory and CPU and can lower the frame rate.

The optional precision configuration module is built by its own GitHub Actions workflow and is automatically loaded when `YuhhhhPosePrecision.dll` is present beside the EXE. ABI v2 configures the model, person/joint thresholds, NMS overlap, track association, joint/box smoothing, and maximum people independently. It selects the larger YOLO26s model; it does not provide a separate inference engine. Both models use the 17 COCO keypoint layout. The model repository identifies its YOLO26 ONNX exports as AGPL-3.0; review that license and the upstream Ultralytics terms before redistribution or commercial use.


## Accuracy notes

The models estimate the 17 COCO body landmarks. A larger model can improve keypoint quality on the COCO benchmark, but it is slower and does not guarantee better results in every scene. Lower confidence thresholds can recover faint or partially occluded joints but can also add false positives. The precision profile therefore exposes confidence, NMS, tracking, and smoothing as separate tuning values. For genuine domain-specific accuracy gains, train or fine-tune on target-domain images with correctly annotated keypoints, then validate on a separate held-out set containing small, occluded, side-on, and crowded people. Unlabeled screenshots cannot teach the model where joints are. The current optional module is a tuned inference profile, not a newly trained model.


## Research: image data for future accuracy training

Use labeled keypoint data rather than collecting arbitrary screenshots:

- **COCO Keypoints 2017** is the primary compatible baseline for this 17-point skeleton. Ultralytics documents 56,599 training image entries and 2,346 validation image entries in its current YOLO pose configuration; the official COCO download page provides the images and annotations. The full image download is large (the official train split is listed at about 18 GB), so do not add it to the Windows runtime ZIP.
- **OCHuman** is a useful extra evaluation/training source for crowded and heavily occluded people. Its published API describes 5,081 images and 13,360 person instances, but only a subset has keypoint annotations; use the correctly annotated subset and check the annotation format before combining it with COCO.
- Keep training and validation images separate. Evaluate pose mAP and inspect per-joint errors; do not judge accuracy from a few attractive sample images.

Sources:
- COCO Keypoints downloads and annotation information: https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/keypoints-2017.htm
- Ultralytics COCO pose dataset layout: https://docs.ultralytics.com/datasets/pose/coco
- OCHuman dataset and annotation notes: https://github.com/liruilong940607/ochumanapi

Review each dataset's terms and the upstream Ultralytics AGPL-3.0 terms before training or redistribution. The current DLL does not train a model or silently upload desktop captures; it only selects the local ONNX model and inference settings.

## Fine-tuning on real pose images

A manual **Train Fine-Tuned Human Pose Model** workflow is included. It downloads the official COCO-Pose dataset through Ultralytics, fine-tunes the pretrained YOLO26s-pose checkpoint, validates on the dataset validation split, exports ONNX, and publishes the model plus metrics as a GitHub Actions artifact.

**Training does not require NVIDIA CUDA.** The current workflow uses a GitHub-hosted Linux runner and automatically uses CUDA when available, otherwise CPU. CPU training is substantially slower; the workflow uses conservative batch/worker settings and a long timeout. Run Actions → Train Fine-Tuned Human Pose Model and compare the resulting validation metrics before replacing the bundled model.

The resulting `yolo26s-pose.onnx` has the filename expected by the optional precision profile. Replace the stock `yolo26s-pose.onnx` beside Yuhhhh.exe with this trained file to test it; keep the original as a backup. Compare the generated `metrics.json` against the baseline before deciding whether to use it.

**Important domain limitation:** COCO contains real-world photographs. It improves general human-pose capability but does not guarantee better recognition of stylized or game-rendered characters. For that, collect permitted screenshots from the target visual domain and annotate the same 17 joints (including visibility), then add a separately held-out validation set. Never use unannotated images as if they were pose labels. Review the COCO and Ultralytics AGPL-3.0 terms before redistributing trained weights.


## Fortnite-specific model research and training

A separate manual workflow, **Train Fortnite Detection Models**, uses the three requested sources as distinct tasks rather than pretending they all contain skeleton annotations:

- **jparedesDS/fortnite-yolo11m** is a gated YOLO11m object-detection checkpoint. Its model card lists two classes, `head` and `player`, and reports validation on 1,014 images / 2,097 instances: precision 0.933, recall 0.739, mAP50 0.828, and mAP50–95 0.668. Access requires accepting the repository conditions while signed in to Hugging Face. The files are not available anonymously.
- **Horia Cobzaru's Roboflow Fortnite Dataset v1** is an object-detection dataset under CC BY 4.0. It contains 1,340 images: 1,174 train and 166 validation, with no test split and no preprocessing/augmentation applied. It exports in YOLOv11/YOLO26 formats. The workflow fine-tunes the YOLO11m checkpoint on this version and exports ONNX plus metrics.
- **olly4/fortnite_characters** is a 1,638-row, approximately 202 MB image/text dataset. Its descriptions include character names and rarity labels. The workflow separately prepares an image-level rarity classifier. This classifier does not locate players or estimate body joints.

### Added 9,835-image Fortnite dataset

The workflow also downloads **gh2stware x aimhub's Fortnite dataset v1** (9,835 source images, CC BY 4.0): https://universe.roboflow.com/gh2stware-x-aimhub/fortnite-z7hzn/dataset/1

It trains a second detector separately and exports `fortnite-skin-detector.onnx` plus its `.pt` weights. This dataset has one `fortnite skin detector` class, so it is deliberately **not merged** with the Horia dataset's head/player labels. The Roboflow version page lists 20,664 train, 1,967 validation, and 980 test exported samples; those split totals include generated/augmented export samples and should not be described as 23,611 unique source images.

Both detector outputs are included in the workflow artifact. They are bounding-box models, not pose/keypoint models. The native EXE now supports the 9,835-image detector as an optional sidecar: after training, download `Yuhhhh-Fortnite-Models`, extract `fortnite-skin-detector.onnx`, and place it in the same folder as `Yuhhhh.exe`. Restart the app; it automatically loads the sidecar and draws orange Fortnite detection boxes. It continues to use the human-pose model for skeleton joints. The separate `fortnite-yolo11m.onnx` head/player detector is also published, but is not auto-loaded by the current EXE.

### Required repository Actions secrets

Before running the Fortnite workflow, add one repository Actions secret:
- `ROBOFLOW_API_KEY`: a Roboflow API key that can download both public dataset versions.

The workflow uses the public Ultralytics `yolo11m.pt` pretrained checkpoint, so the 9,835-image training run does not require a gated Hugging Face token. Run **Actions → Train Fortnite Detection Models**. It auto-selects CUDA if available and otherwise uses CPU; CPU training can take several hours. It publishes `Yuhhhh-Fortnite-Models` with ONNX/weights and validation metrics. The workflow is manual-only.

**Important integration boundary:** these Fortnite sources provide object boxes or image-level character metadata, not the 17 COCO body-joint coordinates that the existing live skeleton renderer requires. The new models are separate training artifacts; the current native EXE does not yet load them. A player/head detector can improve Fortnite-specific localization, but drawing anatomically meaningful joints still requires Fortnite screenshots annotated with the same 17 keypoints and a compatible pose model. Do not replace `yolo26n-pose.onnx` with the detector ONNX—the tensor layouts and tasks differ.

Licensing/access notes: the Roboflow dataset page states CC BY 4.0. The Hugging Face YOLO11m checkpoint is gated and its model card does not clearly declare a redistribution license; obtain and review the publisher's terms before redistributing weights. The Hugging Face character dataset card currently provides only minimal metadata and no clear license statement, so treat its images as research-only until terms are confirmed. Ultralytics training/runtime licensing also needs review before redistribution or commercial use.

Sources:
- https://huggingface.co/jparedesDS/fortnite-yolo11m
- https://universe.roboflow.com/horia-cobzaru-xwdeh/fortnite-dgx8o-7zljn/dataset/1
- https://huggingface.co/datasets/olly4/fortnite_characters
