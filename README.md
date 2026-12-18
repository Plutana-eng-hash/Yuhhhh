# Yuhhhh — Native Windows Human Pose Viewer

Yuhhhh is a native C++17 Windows desktop app. It captures the desktop and draws a live full-body human pose skeleton.

- Native Win32 window; no Python runtime.
- YOLO26n pose model with 17 COCO human keypoints.
- Green connected bones and yellow joint dots for head, torso, arms, hips, knees and ankles.
- Separate worker thread for inference; UI painting stays responsive.
- CPU inference through OpenCV DNN with optimized Release compilation and bounded CPU threads.
- The model is bundled with the Actions ZIP and cached beside the executable.

## Download
Open GitHub Actions, select Build Native C++ Windows EXE, and download Yuhhhh-Native-Windows-x64. Extract the ZIP and double-click Yuhhhh.exe. Keep the ONNX file beside it.

## Local build
Install Visual Studio 2022 C++ tools, CMake, and vcpkg, then:
powershell
$env:VCPKG_ROOT = "C:\vcpkg"
cmake -S . -B build -A x64 -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build --config Release

CPU is the supported default. CUDA requires a custom OpenCV build with CUDA DNN support; this workflow does not claim GPU acceleration. Screen analysis is visual-only and does not read game memory or inject input.

## Runtime files and licensing
The ZIP includes OpenCV runtime DLLs and the pretrained ONNX human-pose model; keep them beside Yuhhhh.exe. The model is distributed by a third-party Hugging Face repository and is based on Ultralytics YOLO26 pose weights. Review the model and Ultralytics licensing terms before redistribution or commercial use.
