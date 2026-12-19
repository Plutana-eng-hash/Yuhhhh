# Yuhhhh — Native Windows Pose Viewer

Yuhhhh is a native C++17 Windows desktop app that captures the desktop and draws a live 17-joint human pose skeleton. It uses ONNX Runtime, attempts DirectML GPU acceleration, and falls back to CPU.

## Build and run

Open **Actions → Build Native C++ Windows EXE** and download the `Yuhhhh-Native-Windows-x64` artifact. Extract the ZIP and run `Yuhhhh.exe`. The package includes the exact `yolo26s-pose.onnx` model the application loads, plus its runtime DLLs.

The native build no longer needs or loads the optional `YuhhhhPosePrecision.dll`. There is no separate precision pseudo-module to build or copy.

## Fortnite image dataset

The Fortnite dataset is gh2stware × aimhub, Roboflow project version 1 (9,835 source images, CC BY 4.0):
https://universe.roboflow.com/gh2stware-x-aimhub/fortnite-z7hzn/dataset/1

The dataset's existing annotations are object bounding boxes, **not body-joint labels**. A box cannot tell a model where the nose, shoulders, elbows, wrists, hips, knees, or ankles are. The current Fortnite detector can draw object boxes; it cannot produce a valid human skeleton.

## Download all images to a GitHub Actions artifact

1. Add the repository Actions secret `ROBOFLOW_API_KEY`.
2. Open **Actions → Prepare Fortnite Image Dataset for Pose Annotation**.
3. Click **Run workflow**.
4. Download the `Yuhhhh-Fortnite-Images-for-Pose-Annotation` artifact from the completed run and extract it.

The workflow stages the full Roboflow export in a GitHub Actions artifact instead of committing thousands of binary images into Git history. This keeps the source repository and normal Windows build small. The artifact contains the exported images, labels, and `data.yaml`; it expires after 14 days.

## Add and edit Fortnite skeletons

Open `tools/fortnite-pose-annotator.html` in a desktop browser. Choose the extracted dataset's image folder. For each image:

- Select one of the 17 COCO joints, then click the correct position on the character.
- Drag dots to correct positions. Connected bones redraw automatically.
- Mark joints visible, occluded, or unlabeled.
- Add multiple people to an image when needed.
- Move through images and export `fortnite-pose-annotations.json`.

The annotation file is a new 17-keypoint dataset, separate from the Roboflow bounding-box labels. The editor lets you draw and correct the skeletons; it does not pretend that the original box annotations contain bone positions.

To train from the corrected skeletons, add the exported JSON to the repository at `training/fortnite-pose-annotations.json` (the file is intentionally not committed because it is your generated annotation work). Then run **Actions → Train Fortnite 17-Joint Pose Model**. The workflow downloads the image dataset again, converts your manually labeled points into YOLO pose labels, fine-tunes YOLO26s-pose, validates it, and uploads `Yuhhhh-Fortnite-17-Joint-Pose-Model`. The ONNX artifact is named `yolo26s-pose.onnx`, which is the model filename the native viewer loads. Start with a representative set of carefully labeled images from both train and validation splits; more labels are not useful if their joint positions are inconsistent.

## Training notes

The **Train Fortnite YOLO26 Detector** workflow downloads dataset version 1 using Roboflow's `yolo26` export, fine-tunes `yolo26n.pt` for 20 epochs at 640×640, validates the checkpoint, exports `fortnite-skin-detector.onnx`, and runs a real ONNX Runtime CPU inference check before uploading the ONNX, `.pt` checkpoint, and metrics as the `Yuhhhh-Fortnite-YOLO26-ONNX` artifact. Add the repository Actions secret `ROBOFLOW_API_KEY`, then open **Actions → Train Fortnite YOLO26 Detector → Run workflow**. The export uses `end2end=False` intentionally: it keeps the raw `[cx, cy, width, height, class scores]` tensor layout expected by the detector parser in `src/main.cpp`. The **Train Fine-Tuned Human Pose Model** workflow is separate and fine-tunes the generic COCO pose model; the YOLO26 detector does not create skeleton keypoints.

A Fortnite-specific skeleton model must be trained on the new keypoint annotations and validated on a held-out set. Do not replace the app's pose model with the Fortnite object-detection ONNX file. The correct deployable result is a trained pose ONNX model packaged beside the EXE as `yolo26s-pose.onnx`; a DLL configuration shim is not a substitute for pose training.

## Licensing

The Roboflow dataset is marked CC BY 4.0; preserve attribution and review the dataset terms before redistribution. Review the upstream Ultralytics/model license before distributing trained model weights or the application.
