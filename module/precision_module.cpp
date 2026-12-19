#define WIN32_LEAN_AND_MEAN
#include <cstdint>

// ABI v2 precision profile. Inference remains in the EXE; this DLL supplies validated model and tracking settings.
struct PoseModuleConfig {
    uint32_t abi;
    const wchar_t* modelFile;
    int inputSize;
    float personThreshold;
    float jointThreshold;
    int maxPeople;
    float nmsIou;
    float trackingIou;
    float jointSmoothing;
    float boxSmoothing;
};

static const PoseModuleConfig kConfig{
    2u, L"yolo26s-pose.onnx", 640,
    0.27f, 0.20f, 16,
    0.50f, 0.10f, 0.34f, 0.44f
};

extern "C" __declspec(dllexport)
const PoseModuleConfig* __cdecl YuhhhhGetPoseModuleConfig() { return &kConfig; }
