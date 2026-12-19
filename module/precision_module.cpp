#define WIN32_LEAN_AND_MEAN
#include <cstdint>

struct PoseModuleConfig {
    uint32_t abi;
    const wchar_t* modelFile;
    int inputSize;
    float personThreshold;
    float jointThreshold;
    int maxPeople;
};

static const PoseModuleConfig kConfig{
    1u,
    L"yolo26s-pose.onnx",
    640,
    0.28f,
    0.22f,
    12
};

// Optional precision profile consumed by Yuhhhh.exe through LoadLibrary/GetProcAddress.
// The DLL is deliberately not loaded unless enable_precision_module.txt exists.
extern "C" __declspec(dllexport)
const PoseModuleConfig* __cdecl YuhhhhGetPoseModuleConfig() {
    return &kConfig;
}
