#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wininet.h>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <dml_provider_factory.h>
#include <atomic>
#include <thread>
#include <mutex>
#include <vector>
#include <string>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <chrono>
#include <cstdint>
#include <limits>
#include <array>
#include <memory>

namespace fs=std::filesystem;
static constexpr int S=640, K=17;
static constexpr const wchar_t* DEFAULT_MODEL_URL=L"https://huggingface.co/prithivMLmods/YOLO26-ONNX/resolve/main/yolo26n-pose/yolo26n-pose.onnx";
static const int EDGES[][2]={{5,6},{5,7},{7,9},{6,8},{8,10},{5,11},{6,12},{11,12},{11,13},{13,15},{12,14},{14,16},{0,1},{0,2},{1,3},{2,4}};
struct Pose{cv::Rect box;cv::Point2f p[K];float c[K]{};float score=0.f;int track=0;};
struct BoxDetection{cv::Rect box;float score=0.f;int classId=0;};
struct PoseModuleConfig{uint32_t abi;const wchar_t* modelFile;const wchar_t* modelUrl;int inputSize;float personThreshold;float jointThreshold;int maxPeople;float nmsIou;float trackingIou;float jointSmoothing;float boxSmoothing;};
using GetPoseModuleConfigFn=const PoseModuleConfig*(*)();
static HMODULE precisionModule=nullptr;static const PoseModuleConfig* precisionConfig=nullptr;
static const wchar_t* selectedModelUrl=DEFAULT_MODEL_URL;
static int inputSize=S,maxPeople=12;static float personThreshold=.32f,jointThreshold=.25f,nmsIou=.45f,trackingIou=.12f,jointSmoothing=.38f,boxSmoothing=.48f;
static std::mutex captureLock;static cv::Mat latestCapture;static uint64_t captureSequence=0;
static std::atomic<bool> live{true}; static std::mutex frameLock,statusLock;
static cv::Mat displayFrame,underlayFrame; static std::vector<Pose> displayPoses; static std::vector<BoxDetection> displayDetections; static std::wstring status=L"Starting…"; static std::atomic<int> latency{0},inferFps{0}; static HWND wnd=nullptr;

static void setStatus(const std::wstring&s){{std::lock_guard<std::mutex>g(statusLock);status=s;}if(wnd)PostMessageW(wnd,WM_APP+1,0,0);}
static std::wstring getStatus(){std::lock_guard<std::mutex>g(statusLock);return status;}
static fs::path exeDir(){wchar_t p[MAX_PATH]{};GetModuleFileNameW(nullptr,p,MAX_PATH);return fs::path(p).parent_path();}
static bool getModel(const fs::path&p,const wchar_t*url){
 if(fs::exists(p)&&fs::file_size(p)>1000000)return true;
 setStatus(L"Downloading human pose model…");
 HINTERNET h=InternetOpenW(L"Yuhhhh/1.0",INTERNET_OPEN_TYPE_PRECONFIG,nullptr,nullptr,0);if(!h)return false;
 HINTERNET u=InternetOpenUrlW(h,url,nullptr,0,INTERNET_FLAG_RELOAD|INTERNET_FLAG_SECURE,0);
 if(!u){InternetCloseHandle(h);return false;}
 fs::path tmp=p;tmp+=L".download";HANDLE f=CreateFileW(tmp.c_str(),GENERIC_WRITE,0,nullptr,CREATE_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
 if(f==INVALID_HANDLE_VALUE){InternetCloseHandle(u);InternetCloseHandle(h);return false;}
 char b[65536];DWORD n=0,w=0;bool ok=true;while(InternetReadFile(u,b,sizeof(b),&n)&&n){if(!WriteFile(f,b,n,&w,nullptr)||w!=n){ok=false;break;}}
 CloseHandle(f);InternetCloseHandle(u);InternetCloseHandle(h);
 if(ok&&fs::exists(tmp)&&fs::file_size(tmp)>1000000){std::error_code e;fs::rename(tmp,p,e);if(e){fs::remove(p,e);fs::rename(tmp,p,e);}return !e;}fs::remove(tmp);return false;
}
static cv::Mat captureRaw(){
 int w=GetSystemMetrics(SM_CXSCREEN),h=GetSystemMetrics(SM_CYSCREEN);
 HDC screen=GetDC(nullptr),mem=CreateCompatibleDC(screen);
 HBITMAP bitmap=CreateCompatibleBitmap(screen,w,h);HGDIOBJ previous=SelectObject(mem,bitmap);
 BitBlt(mem,0,0,w,h,screen,0,0,SRCCOPY|CAPTUREBLT);SelectObject(mem,previous);
 BITMAPINFO bi{};bi.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);bi.bmiHeader.biWidth=w;bi.bmiHeader.biHeight=-h;bi.bmiHeader.biPlanes=1;bi.bmiHeader.biBitCount=24;bi.bmiHeader.biCompression=BI_RGB;
 int stride=(w*3+3)&~3;std::vector<unsigned char> buf((size_t)stride*h);
 GetDIBits(mem,bitmap,0,h,buf.data(),&bi,DIB_RGB_COLORS);
 cv::Mat out(h,w,CV_8UC3);for(int y=0;y<h;y++)memcpy(out.ptr(y),buf.data()+(size_t)y*stride,(size_t)w*3);
 DeleteObject(bitmap);DeleteDC(mem);ReleaseDC(nullptr,screen);return out;
}
static cv::Mat capture(){
 cv::Mat out=captureRaw();
 // Replace the app window area with the clean desktop captured before the app was shown.
 // This prevents self-detection without painting a black rectangle over the preview.
 if(!out.empty()&&!underlayFrame.empty()&&wnd){
  RECT r{};if(GetWindowRect(wnd,&r)){
   int x1=std::clamp((int)r.left,0,out.cols),y1=std::clamp((int)r.top,0,out.rows);
   int x2=std::clamp((int)r.right,0,out.cols),y2=std::clamp((int)r.bottom,0,out.rows);
   if(x2>x1&&y2>y1&&underlayFrame.size()==out.size())
    underlayFrame(cv::Rect(x1,y1,x2-x1,y2-y1)).copyTo(out(cv::Rect(x1,y1,x2-x1,y2-y1)));
  }
 }
 return out;
}
static float val(const cv::Mat&o,int r,int c,int rows,int cols){if(o.size[1]==rows&&o.size[2]==cols)return o.ptr<float>(0,r)[c];return o.ptr<float>(0,c)[r];}
static float iou(const cv::Rect&a,const cv::Rect&b){
 int x1=std::max(a.x,b.x),y1=std::max(a.y,b.y),x2=std::min(a.x+a.width,b.x+b.width),y2=std::min(a.y+a.height,b.y+b.height);
 int iw=std::max(0,x2-x1),ih=std::max(0,y2-y1);float inter=(float)iw*ih,uni=(float)a.area()+b.area()-inter;return uni>0?inter/uni:0.f;
}
static std::vector<Pose> runPose(Ort::Session& session,const cv::Mat& im){
 const int side=inputSize;const float scale=std::min(side/(float)im.cols,side/(float)im.rows);
 int nw=std::max(1,(int)std::round(im.cols*scale)),nh=std::max(1,(int)std::round(im.rows*scale));
 int px=(side-nw)/2,py=(side-nh)/2;
 cv::Mat canvas(side,side,CV_8UC3,cv::Scalar(114,114,114)),rs;
 cv::resize(im,rs,{nw,nh},0,0,cv::INTER_LINEAR);rs.copyTo(canvas({px,py,nw,nh}));
 // ONNX Runtime expects NCHW RGB float input. Keep preprocessing outside the GPU session
 // so the same tensor is used by DirectML and the CPU fallback.
 std::vector<float> input((size_t)3*side*side);
 for(int y=0;y<side;y++){const cv::Vec3b*row=canvas.ptr<cv::Vec3b>(y);for(int x=0;x<side;x++){
  const auto&v=row[x];size_t i=(size_t)y*side+x;
  input[i]=(float)v[2]/255.f;input[(size_t)side*side+i]=(float)v[1]/255.f;input[(size_t)2*side*side+i]=(float)v[0]/255.f;
 }}
 std::array<int64_t,4> dims{1,3,side,side};
 Ort::MemoryInfo mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
 Ort::Value tensor=Ort::Value::CreateTensor<float>(mem,input.data(),input.size(),dims.data(),dims.size());
 Ort::AllocatorWithDefaultOptions allocator;
 auto inputName=session.GetInputNameAllocated(0,allocator);
 auto outputName=session.GetOutputNameAllocated(0,allocator);
 const char* inNames[]={inputName.get()};const char* outNames[]={outputName.get()};
 auto outputs=session.Run(Ort::RunOptions{nullptr},inNames,&tensor,1,outNames,1);
 if(outputs.empty()||!outputs[0].IsTensor())return {};
 auto info=outputs[0].GetTensorTypeAndShapeInfo();auto shape=info.GetShape();
 if(shape.size()!=3||shape[0]!=1)return {};
 const float*data=outputs[0].GetTensorData<float>();
 const bool channelFirst=(shape[1]==56);const int rows=(int)(channelFirst?shape[2]:shape[1]);
 const int cols=(int)(channelFirst?shape[1]:shape[2]);if(cols<56||rows<=0)return {};
 auto at=[&](int row,int col)->float{return channelFirst?data[(size_t)col*rows+row]:data[(size_t)row*cols+col];};
 std::vector<Pose> candidates,kept;
 for(int i=0;i<rows;i++){
  float conf=at(i,4);if(!std::isfinite(conf)||conf<personThreshold)continue;
  float cx=at(i,0),cy=at(i,1),bw=at(i,2),bh=at(i,3);
  if(!std::isfinite(cx)||!std::isfinite(cy)||!std::isfinite(bw)||!std::isfinite(bh)||bw<=1||bh<=1)continue;
  int l=std::clamp((int)std::lround((cx-bw*.5f-px)/scale),0,im.cols-1);
  int t=std::clamp((int)std::lround((cy-bh*.5f-py)/scale),0,im.rows-1);
  int r=std::clamp((int)std::lround((cx+bw*.5f-px)/scale),0,im.cols-1);
  int bot=std::clamp((int)std::lround((cy+bh*.5f-py)/scale),0,im.rows-1);
  if(r<=l||bot<=t)continue;
  Pose p{};p.score=conf;p.box={l,t,r-l,bot-t};
  for(int k=0;k<K;k++){
   float kx=at(i,5+k*3),ky=at(i,6+k*3),kc=at(i,7+k*3);
   p.p[k]={std::clamp((kx-px)/scale,0.f,(float)(im.cols-1)),std::clamp((ky-py)/scale,0.f,(float)(im.rows-1))};
   p.c[k]=std::isfinite(kc)?kc:0.f;
  }
  candidates.push_back(p);
 }
 std::sort(candidates.begin(),candidates.end(),[](const Pose&a,const Pose&b){return a.score>b.score;});
 for(const auto&p:candidates){bool overlap=false;for(const auto&q:kept)if(iou(p.box,q.box)>nmsIou){overlap=true;break;}if(!overlap)kept.push_back(p);if(kept.size()>=(size_t)maxPeople)break;}
 return kept;
}
static std::vector<BoxDetection> runObjectDetector(Ort::Session& session,const cv::Mat& im){
 const int side=S;const float scale=std::min(side/(float)im.cols,side/(float)im.rows);
 int nw=std::max(1,(int)std::round(im.cols*scale)),nh=std::max(1,(int)std::round(im.rows*scale));
 int px=(side-nw)/2,py=(side-nh)/2;
 cv::Mat canvas(side,side,CV_8UC3,cv::Scalar(114,114,114)),rs;
 cv::resize(im,rs,{nw,nh},0,0,cv::INTER_LINEAR);rs.copyTo(canvas({px,py,nw,nh}));
 std::vector<float> input((size_t)3*side*side);
 for(int y=0;y<side;y++){const cv::Vec3b*row=canvas.ptr<cv::Vec3b>(y);for(int x=0;x<side;x++){
  const auto&v=row[x];size_t i=(size_t)y*side+x;
  input[i]=(float)v[2]/255.f;input[(size_t)side*side+i]=(float)v[1]/255.f;input[(size_t)2*side*side+i]=(float)v[0]/255.f;
 }}
 std::array<int64_t,4> dims{1,3,side,side};
 Ort::MemoryInfo mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
 Ort::Value tensor=Ort::Value::CreateTensor<float>(mem,input.data(),input.size(),dims.data(),dims.size());
 Ort::AllocatorWithDefaultOptions allocator;auto in=session.GetInputNameAllocated(0,allocator);auto out=session.GetOutputNameAllocated(0,allocator);
 const char* ins[]={in.get()};const char* outs[]={out.get()};
 auto values=session.Run(Ort::RunOptions{nullptr},ins,&tensor,1,outs,1);
 if(values.empty()||!values[0].IsTensor())return {};
 auto shape=values[0].GetTensorTypeAndShapeInfo().GetShape();
 if(shape.size()!=3||shape[0]!=1)return {};
 const float* data=values[0].GetTensorData<float>();
 const bool channelFirst=shape[1]<shape[2];
 const int features=(int)(channelFirst?shape[1]:shape[2]);
 const int count=(int)(channelFirst?shape[2]:shape[1]);
 if(features<5||count<=0)return {};
 auto at=[&](int i,int j)->float{return channelFirst?data[(size_t)j*count+i]:data[(size_t)i*features+j];};
 std::vector<BoxDetection> found;std::vector<cv::Rect> boxes;std::vector<float> scores;
 for(int i=0;i<count;i++){
  float best=0.f;int cls=0;
  for(int c=4;c<features;c++){float v=at(i,c);if(std::isfinite(v)&&v>best){best=v;cls=c-4;}}
  if(best<.25f)continue;
  float cx=at(i,0),cy=at(i,1),bw=at(i,2),bh=at(i,3);
  if(!std::isfinite(cx)||!std::isfinite(cy)||!std::isfinite(bw)||!std::isfinite(bh)||bw<=1||bh<=1)continue;
  int l=std::clamp((int)std::lround((cx-bw*.5f-px)/scale),0,im.cols-1);
  int t=std::clamp((int)std::lround((cy-bh*.5f-py)/scale),0,im.rows-1);
  int r=std::clamp((int)std::lround((cx+bw*.5f-px)/scale),0,im.cols-1);
  int b=std::clamp((int)std::lround((cy+bh*.5f-py)/scale),0,im.rows-1);
  if(r<=l||b<=t)continue;
  found.push_back({cv::Rect(l,t,r-l,b-t),best,cls});
 }
 std::sort(found.begin(),found.end(),[](const BoxDetection&a,const BoxDetection&b){return a.score>b.score;});
 std::vector<BoxDetection> kept;
 for(const auto&d:found){bool overlap=false;for(const auto&k:kept)if(iou(d.box,k.box)>.45f){overlap=true;break;}if(!overlap)kept.push_back(d);if(kept.size()>=30)break;}
 return kept;
}
static void drawPreview(cv::Mat&im,const std::vector<Pose>&poses,const std::vector<BoxDetection>&detections,float sx,float sy){
 auto point=[&](const cv::Point2f&p){return cv::Point(cvRound(p.x*sx),cvRound(p.y*sy));};
 for(const auto&d:detections){
  cv::Rect r(cvRound(d.box.x*sx),cvRound(d.box.y*sy),std::max(1,cvRound(d.box.width*sx)),std::max(1,cvRound(d.box.height*sy)));
  cv::rectangle(im,r,cv::Scalar(0,165,255),2,cv::LINE_AA);
  char tag[48];std::snprintf(tag,sizeof(tag),"FORTNITE %d%%", (int)std::lround(d.score*100.f));
  cv::putText(im,tag,{std::max(2,r.x),std::max(14,r.y-4)},cv::FONT_HERSHEY_SIMPLEX,.4,cv::Scalar(0,0,0),3,cv::LINE_AA);
  cv::putText(im,tag,{std::max(2,r.x),std::max(14,r.y-4)},cv::FONT_HERSHEY_SIMPLEX,.4,cv::Scalar(0,190,255),1,cv::LINE_AA);
 }
 for(const auto&p:poses){
  cv::Rect r(cvRound(p.box.x*sx),cvRound(p.box.y*sy),std::max(1,cvRound(p.box.width*sx)),std::max(1,cvRound(p.box.height*sy)));
  cv::rectangle(im,r,cv::Scalar(45,235,70),1,cv::LINE_AA);
  for(const auto&e:EDGES){int a=e[0],b=e[1];if(p.c[a]>jointThreshold&&p.c[b]>jointThreshold){
   cv::line(im,point(p.p[a]),point(p.p[b]),cv::Scalar(40,235,70),2,cv::LINE_AA);
  }}
  if(p.c[0]>jointThreshold)cv::circle(im,point(p.p[0]),std::clamp(cvRound(p.box.width*sx/20.f),3,8),cv::Scalar(40,235,70),1,cv::LINE_AA);
  for(int k=0;k<K;k++)if(p.c[k]>jointThreshold){cv::Point q=point(p.p[k]);cv::circle(im,q,3,cv::Scalar(0,245,255),-1,cv::LINE_AA);cv::circle(im,q,4,cv::Scalar(20,30,10),1,cv::LINE_AA);}
  int labelX=std::clamp(r.x+r.width-66,2,std::max(2,im.cols-68));
  int labelY=std::clamp(r.y-5,16,std::max(16,im.rows-4));
  char tag[40];std::snprintf(tag,sizeof(tag),"#%d %d%%",p.track,(int)std::lround(p.score*100.f));
  cv::putText(im,tag,{labelX,labelY},cv::FONT_HERSHEY_SIMPLEX,.38,cv::Scalar(0,0,0),3,cv::LINE_AA);
  cv::putText(im,tag,{labelX,labelY},cv::FONT_HERSHEY_SIMPLEX,.38,cv::Scalar(255,255,255),1,cv::LINE_AA);
 }
 char perf[96];std::snprintf(perf,sizeof(perf),"FPS: %d  INFER: %d ms",inferFps.load(),latency.load());
 cv::putText(im,perf,{7,17},cv::FONT_HERSHEY_SIMPLEX,.42,cv::Scalar(0,0,0),2,cv::LINE_AA);
 cv::putText(im,perf,{7,17},cv::FONT_HERSHEY_SIMPLEX,.42,cv::Scalar(65,245,100),1,cv::LINE_AA);
 char people[48];std::snprintf(people,sizeof(people),"PEOPLE: %zu",poses.size());
 cv::putText(im,people,{7,35},cv::FONT_HERSHEY_SIMPLEX,.38,cv::Scalar(0,0,0),2,cv::LINE_AA);
 cv::putText(im,people,{7,35},cv::FONT_HERSHEY_SIMPLEX,.38,cv::Scalar(65,245,100),1,cv::LINE_AA);
}
static void captureWorker(){
 while(live){auto t=std::chrono::steady_clock::now();cv::Mat f=capture();if(!f.empty()){std::lock_guard<std::mutex>g(captureLock);latestCapture=std::move(f);++captureSequence;}
  auto elapsed=std::chrono::steady_clock::now()-t;auto wait=std::chrono::milliseconds(25)-std::chrono::duration_cast<std::chrono::milliseconds>(elapsed);if(wait.count()>0)std::this_thread::sleep_for(wait);
 }
}
static std::vector<Pose> smoothPoses(const std::vector<Pose>&in){
 static std::vector<Pose> previous;static int nextTrack=1;std::vector<Pose> out=in;std::vector<bool> used(previous.size(),false);
 for(auto&cur:out){int best=-1;float bestIou=trackingIou;
  for(size_t j=0;j<previous.size();++j){if(used[j])continue;float v=iou(cur.box,previous[j].box);if(v>bestIou){bestIou=v;best=(int)j;}}
  if(best>=0){used[(size_t)best]=true;const Pose&old=previous[(size_t)best];cur.track=old.track;
   const float boxAlpha=boxSmoothing,pointAlpha=jointSmoothing;
   cur.box.x=cvRound(old.box.x*(1.f-boxAlpha)+cur.box.x*boxAlpha);cur.box.y=cvRound(old.box.y*(1.f-boxAlpha)+cur.box.y*boxAlpha);
   cur.box.width=cvRound(old.box.width*(1.f-boxAlpha)+cur.box.width*boxAlpha);cur.box.height=cvRound(old.box.height*(1.f-boxAlpha)+cur.box.height*boxAlpha);
   for(int k=0;k<K;k++)if(cur.c[k]>jointThreshold&&old.c[k]>jointThreshold){cur.p[k].x=old.p[k].x*(1.f-pointAlpha)+cur.p[k].x*pointAlpha;cur.p[k].y=old.p[k].y*(1.f-pointAlpha)+cur.p[k].y*pointAlpha;}
  }else cur.track=nextTrack++;
 }
 previous=out;return out;
}
static void worker(){
 try{
  auto dir=exeDir();fs::path model=dir/L"yolo26n-pose.onnx";
  // Optional module is discovered automatically beside the EXE. No marker file or setting is needed.
  const fs::path modulePath=dir/L"YuhhhhPosePrecision.dll";
  if(fs::exists(modulePath)){
   precisionModule=LoadLibraryW(modulePath.c_str());
   if(precisionModule){
    auto get=(GetPoseModuleConfigFn)GetProcAddress(precisionModule,"YuhhhhGetPoseModuleConfig");
    if(get){
     const PoseModuleConfig* candidate=get();
     if(candidate&&candidate->abi==2&&candidate->modelFile&&candidate->modelUrl&&
        candidate->inputSize>=320&&candidate->inputSize<=1280&&
        candidate->maxPeople>=1&&candidate->maxPeople<=64&&
        candidate->personThreshold>=0.f&&candidate->personThreshold<=1.f&&
        candidate->jointThreshold>=0.f&&candidate->jointThreshold<=1.f&&candidate->nmsIou>=0.10f&&candidate->nmsIou<=0.90f&&candidate->trackingIou>=0.01f&&candidate->trackingIou<=0.90f&&candidate->jointSmoothing>=0.05f&&candidate->jointSmoothing<=1.f&&candidate->boxSmoothing>=0.05f&&candidate->boxSmoothing<=1.f){
      fs::path modelName(candidate->modelFile);
      if(modelName==modelName.filename()&&!modelName.empty()){
       precisionConfig=candidate;model=dir/modelName;selectedModelUrl=candidate->modelUrl;inputSize=candidate->inputSize;
       personThreshold=candidate->personThreshold;jointThreshold=candidate->jointThreshold;
       maxPeople=candidate->maxPeople;nmsIou=candidate->nmsIou;trackingIou=candidate->trackingIou;jointSmoothing=candidate->jointSmoothing;boxSmoothing=candidate->boxSmoothing;
       setStatus(L"Optional precision module found — loading its model…");
      }
     }
    }
    if(!precisionConfig){FreeLibrary(precisionModule);precisionModule=nullptr;setStatus(L"Optional module invalid — using built-in default.");}
   }else setStatus(L"Optional module couldn't load — using built-in default.");
  }
  if(!getModel(model,selectedModelUrl)){setStatus(L"Pose model download failed — check internet.");return;}
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"Yuhhhh");
  Ort::SessionOptions gpuOptions;gpuOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  gpuOptions.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);gpuOptions.SetIntraOpNumThreads(1);gpuOptions.SetInterOpNumThreads(1);
  bool gpuActive=false;std::unique_ptr<Ort::Session> session;
  try{
   Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(static_cast<OrtSessionOptions*>(gpuOptions),0));
   session=std::make_unique<Ort::Session>(env,model.c_str(),gpuOptions);gpuActive=true;
  }catch(const Ort::Exception&){
   setStatus(L"GPU provider unavailable — switching to CPU…");
  }
  if(!session){
   Ort::SessionOptions cpuOptions;cpuOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
   cpuOptions.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
   cpuOptions.SetIntraOpNumThreads(std::clamp((int)std::thread::hardware_concurrency()/2,1,4));
   cpuOptions.SetInterOpNumThreads(1);
   session=std::make_unique<Ort::Session>(env,model.c_str(),cpuOptions);
  }
  // Optional Fortnite detector sidecar: place fortnite-skin-detector.onnx beside the EXE.
  // It draws object boxes only; it does not generate skeleton joints.
  std::unique_ptr<Ort::Session> fortniteSession;
  fs::path fortnitePath=dir/L"fortnite-skin-detector.onnx";
  if(fs::exists(fortnitePath)&&fs::file_size(fortnitePath)>1000000){
   try{Ort::SessionOptions detOptions;detOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    detOptions.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);detOptions.SetIntraOpNumThreads(1);detOptions.SetInterOpNumThreads(1);
    fortniteSession=std::make_unique<Ort::Session>(env,fortnitePath.c_str(),detOptions);
   }catch(const Ort::Exception&){fortniteSession.reset();}
  }
  // Warm up once so the first visible frame does not pay the model initialization cost.
  cv::Mat warm(inputSize,inputSize,CV_8UC3,cv::Scalar(114,114,114));
  (void)runPose(*session,warm);
  setStatus(gpuActive?L"Live • DirectML GPU acceleration":L"Live • ONNX Runtime CPU fallback");
  uint64_t seen=0;int completed=0,detectorTick=0;std::vector<BoxDetection> latestDetections;auto fpsWindow=std::chrono::steady_clock::now();
  while(live){cv::Mat f;uint64_t seq=0;{std::lock_guard<std::mutex>g(captureLock);seq=captureSequence;if(seq!=seen&&!latestCapture.empty())f=latestCapture.clone();}
   if(f.empty()){std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;}
   seen=seq;auto t=std::chrono::steady_clock::now();auto poses=smoothPoses(runPose(*session,f));
   if(fortniteSession&&((detectorTick++%3)==0)){try{latestDetections=runObjectDetector(*fortniteSession,f);}catch(const Ort::Exception&){latestDetections.clear();}}
   latency=(int)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-t).count();
   ++completed;auto now=std::chrono::steady_clock::now();if(now-fpsWindow>=std::chrono::seconds(1)){
    inferFps=completed;completed=0;fpsWindow=now;
   }
   {std::lock_guard<std::mutex>g(frameLock);displayFrame=std::move(f);displayPoses=std::move(poses);displayDetections=latestDetections;}
   if(wnd)InvalidateRect(wnd,nullptr,FALSE);
  }
 }catch(const Ort::Exception&e){std::string msg=e.what();std::wstring ws(msg.begin(),msg.end());setStatus(L"ONNX Runtime error: "+ws);}
 catch(const cv::Exception&e){std::string msg=e.what();std::wstring ws(msg.begin(),msg.end());setStatus(L"Vision error: "+ws);}
 catch(...){setStatus(L"Unexpected native error");}
 if(precisionModule){FreeLibrary(precisionModule);precisionModule=nullptr;}
}
static void paint(HWND h,HDC dc){
 RECT rc{};GetClientRect(h,&rc);FillRect(dc,&rc,(HBRUSH)GetStockObject(BLACK_BRUSH));
 cv::Mat frame;std::vector<Pose> poses;std::vector<BoxDetection> detections;
 {std::lock_guard<std::mutex>g(frameLock);if(!displayFrame.empty())frame=displayFrame.clone();poses=displayPoses;detections=displayDetections;}
 RECT box{5,5,rc.right-5,rc.bottom-5};int bw=box.right-box.left,bh=box.bottom-box.top;
 if(frame.empty()){SetBkMode(dc,TRANSPARENT);SetTextColor(dc,RGB(220,230,240));const wchar_t*msg=L"Starting screen capture…";TextOutW(dc,12,12,msg,(int)wcslen(msg));return;}
 double scale=std::min(bw/(double)frame.cols,bh/(double)frame.rows);
 int dw=std::max(1,(int)std::lround(frame.cols*scale)),dh=std::max(1,(int)std::lround(frame.rows*scale));
 int dx=box.left+(bw-dw)/2,dy=box.top+(bh-dh)/2;
 cv::Mat view;cv::resize(frame,view,cv::Size(dw,dh),0,0,scale<1.0?cv::INTER_AREA:cv::INTER_CUBIC);
 drawPreview(view,poses,detections,(float)dw/frame.cols,(float)dh/frame.rows);
 int stride=(dw*3+3)&~3;std::vector<unsigned char>dib((size_t)stride*dh,0);
 for(int y=0;y<dh;y++)memcpy(dib.data()+(size_t)y*stride,view.ptr(y),(size_t)dw*3);
 BITMAPINFO bi{};bi.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);bi.bmiHeader.biWidth=dw;bi.bmiHeader.biHeight=-dh;bi.bmiHeader.biPlanes=1;bi.bmiHeader.biBitCount=24;bi.bmiHeader.biCompression=BI_RGB;
 SetStretchBltMode(dc,HALFTONE);SetBrushOrgEx(dc,0,0,nullptr);
 StretchDIBits(dc,dx,dy,dw,dh,0,0,dw,dh,dib.data(),&bi,DIB_RGB_COLORS,SRCCOPY);
 HPEN pen=CreatePen(PS_SOLID,1,RGB(70,190,220));HGDIOBJ oldPen=SelectObject(dc,pen);HGDIOBJ oldBrush=SelectObject(dc,GetStockObject(HOLLOW_BRUSH));
 Rectangle(dc,dx-1,dy-1,dx+dw+1,dy+dh+1);SelectObject(dc,oldBrush);SelectObject(dc,oldPen);DeleteObject(pen);
}
static LRESULT CALLBACK proc(HWND h,UINT m,WPARAM w,LPARAM l){if(m==WM_PAINT){PAINTSTRUCT p;HDC d=BeginPaint(h,&p);paint(h,d);EndPaint(h,&p);return 0;}if(m==WM_ERASEBKGND)return 1;if(m==WM_APP+1){InvalidateRect(h,nullptr,FALSE);return 0;}if(m==WM_DESTROY){live=false;PostQuitMessage(0);return 0;}return DefWindowProcW(h,m,w,l);}
int WINAPI wWinMain(HINSTANCE i,HINSTANCE,PWSTR,int show){
 SetProcessDPIAware();
 // Save a clean desktop image before the preview window exists; the app window
 // is replaced with this underlay in subsequent captures to avoid self-detection.
 underlayFrame=captureRaw();
 WNDCLASSEXW c{sizeof(c)};c.lpfnWndProc=proc;c.hInstance=i;c.hCursor=LoadCursor(nullptr,IDC_ARROW);c.hbrBackground=(HBRUSH)(COLOR_WINDOW+1);c.lpszClassName=L"YuhhhhNative";RegisterClassExW(&c);
 DWORD style=WS_OVERLAPPEDWINDOW;RECT wr{0,0,350,380};AdjustWindowRect(&wr,style,FALSE);
 wnd=CreateWindowExW(0,c.lpszClassName,L"Yuhhhh — Human Pose ESP",style,CW_USEDEFAULT,CW_USEDEFAULT,wr.right-wr.left,wr.bottom-wr.top,nullptr,nullptr,i,nullptr);
 if(!wnd)return 1;ShowWindow(wnd,show);UpdateWindow(wnd);
 std::thread cap(captureWorker);std::thread infer(worker);MSG msg;while(GetMessageW(&msg,nullptr,0,0)>0){TranslateMessage(&msg);DispatchMessageW(&msg);}
 live=false;if(cap.joinable())cap.join();if(infer.joinable())infer.join();return 0;
}
