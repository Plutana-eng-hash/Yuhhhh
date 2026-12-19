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
#include <ctime>

namespace fs=std::filesystem;
static constexpr int S=640, K=17;
static constexpr const wchar_t* DEFAULT_MODEL_URL=L"https://huggingface.co/prithivMLmods/YOLO26-ONNX/resolve/1079a1c407c945f7af2c7cf8fa30e3bcfba518b5/yolo26s-pose/yolo26s-pose.onnx";
static const int EDGES[][2]={{5,6},{5,7},{7,9},{6,8},{8,10},{5,11},{6,12},{11,12},{11,13},{13,15},{12,14},{14,16},{0,1},{0,2},{1,3},{2,4}};
struct Pose{cv::Rect box;cv::Point2f p[K];float c[K]{};float score=0.f;int track=0;};
struct BoxDetection{cv::Rect box;float score=0.f;int classId=0;};
static int inputSize=S,maxPeople=16;static float personThreshold=.15f,jointThreshold=.15f,nmsIou=.50f,trackingIou=.10f,jointSmoothing=.34f,boxSmoothing=.44f;
static std::mutex captureLock;static cv::Mat latestCapture;static uint64_t captureSequence=0;
static std::atomic<bool> live{true}; static std::mutex frameLock,statusLock;
static cv::Mat displayFrame,underlayFrame; static std::vector<Pose> displayPoses; static std::vector<BoxDetection> displayDetections; static std::wstring status=L"Starting…"; static std::atomic<int> latency{0},inferFps{0}; static HWND wnd=nullptr;
static std::mutex logLock;
static void logMessage(const char* level,const char* message){
 std::lock_guard<std::mutex> guard(logLock);
 SYSTEMTIME now{};GetLocalTime(&now);
 char line[4096]{};
 std::snprintf(line,sizeof(line),"[%02u:%02u:%02u.%03u] [%s] %s\r\n",now.wHour,now.wMinute,now.wSecond,now.wMilliseconds,level,message?message:"");
 OutputDebugStringA(line);
 if(GetStdHandle(STD_OUTPUT_HANDLE))std::fputs(line,stdout),std::fflush(stdout);
}
static void logWide(const char* level,const std::wstring& message){
 if(message.empty()){logMessage(level,"");return;}
 int n=WideCharToMultiByte(CP_UTF8,0,message.data(),(int)message.size(),nullptr,0,nullptr,nullptr);
 std::string utf8((size_t)std::max(0,n),'\0');
 if(n>0)WideCharToMultiByte(CP_UTF8,0,message.data(),(int)message.size(),utf8.data(),n,nullptr,nullptr);
 logMessage(level,utf8.c_str());
}
static void initDebugConsole(){
 if(!AllocConsole())return;
 SetConsoleTitleW(L"Plt - Debug Output");
 FILE* stream=nullptr;
 freopen_s(&stream,"CONOUT$","w",stdout);
 freopen_s(&stream,"CONOUT$","w",stderr);
 SetConsoleOutputCP(CP_UTF8);
 logMessage("INFO","Plt debug console started.");
 logMessage("INFO","Diagnostics: capture, model loading, inference, provider and errors.");
}
static void setStatus(const std::wstring&s){{std::lock_guard<std::mutex>g(statusLock);status=s;}logWide("STATUS",s);if(wnd)PostMessageW(wnd,WM_APP+1,0,0);}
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
 if(w<=0||h<=0)return {};
 HDC screen=GetDC(nullptr);if(!screen)return {};
 HDC mem=CreateCompatibleDC(screen);if(!mem){ReleaseDC(nullptr,screen);return {};}
 // Use a top-down 32-bit DIB section. The previous GetDIBits path queried a
 // bitmap while it was still selected into the memory DC; on some systems that
 // returns an empty/black frame. A DIB section gives us the pixels directly.
 BITMAPINFO bi{};
 bi.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);
 bi.bmiHeader.biWidth=w;
 bi.bmiHeader.biHeight=-h;
 bi.bmiHeader.biPlanes=1;
 bi.bmiHeader.biBitCount=32;
 bi.bmiHeader.biCompression=BI_RGB;
 void* pixels=nullptr;
 HBITMAP bitmap=CreateDIBSection(screen,&bi,DIB_RGB_COLORS,&pixels,nullptr,0);
 if(!bitmap||!pixels){if(bitmap)DeleteObject(bitmap);DeleteDC(mem);ReleaseDC(nullptr,screen);return {};}
 HGDIOBJ previous=SelectObject(mem,bitmap);
 BOOL copied=BitBlt(mem,0,0,w,h,screen,0,0,SRCCOPY|CAPTUREBLT);
 GdiFlush();
 cv::Mat out;
 if(copied){
  cv::Mat bgra(h,w,CV_8UC4,pixels,(size_t)w*4);
  cv::cvtColor(bgra,out,cv::COLOR_BGRA2BGR);
 }
 SelectObject(mem,previous);
 DeleteObject(bitmap);DeleteDC(mem);ReleaseDC(nullptr,screen);
 return out;
}
static cv::Mat capture(){
 // Do not paste a stale startup screenshot over the app window: that created
 // a bright frozen rectangle and trails when the window moved.
 return captureRaw();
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
 const bool channelFirst=(shape[1]<shape[2]);
 const int rows=(int)(channelFirst?shape[2]:shape[1]);
 const int cols=(int)(channelFirst?shape[1]:shape[2]);
 // Ultralytics exports either raw [1,56,anchors] (xywh + score + 17x3)
 // or end-to-end [1,1000,57] (xyxy + score + class + 17x3).
 if(cols<56||rows<=0)return {};
 const bool endToEnd=(cols>=57);
 const int keypointOffset=endToEnd?6:5;
 auto at=[&](int row,int col)->float{return channelFirst?data[(size_t)col*rows+row]:data[(size_t)row*cols+col];};
 static std::atomic<bool> shapeLogged{false};
 if(!shapeLogged.exchange(true)){char msg[192];std::snprintf(msg,sizeof(msg),"Pose output tensor: [%lld,%lld,%lld], layout=%s, format=%s.",(long long)shape[0],(long long)shape[1],(long long)shape[2],channelFirst?"channels-first":"rows-first",endToEnd?"end-to-end xyxy":"raw xywh");logMessage("INFO",msg);}
 std::vector<Pose> candidates,kept;
 int scoreAccepted=0,validBoxes=0;
 for(int i=0;i<rows;i++){
  float conf=at(i,4);if(!std::isfinite(conf)||conf<personThreshold)continue;
  ++scoreAccepted;
  float x1,y1,x2,y2;
  if(endToEnd){
   // NMS-free YOLO26 pose exports already contain xyxy boxes and a class id.
   x1=at(i,0);y1=at(i,1);x2=at(i,2);y2=at(i,3);
  }else{
   float cx=at(i,0),cy=at(i,1),bw=at(i,2),bh=at(i,3);
   x1=cx-bw*.5f;y1=cy-bh*.5f;x2=cx+bw*.5f;y2=cy+bh*.5f;
  }
  if(!std::isfinite(x1)||!std::isfinite(y1)||!std::isfinite(x2)||!std::isfinite(y2)||x2<=x1||y2<=y1)continue;
  int l=std::clamp((int)std::lround((x1-px)/scale),0,im.cols-1);
  int t=std::clamp((int)std::lround((y1-py)/scale),0,im.rows-1);
  int r=std::clamp((int)std::lround((x2-px)/scale),0,im.cols-1);
  int bot=std::clamp((int)std::lround((y2-py)/scale),0,im.rows-1);
  if(r<=l||bot<=t)continue;
  ++validBoxes;
  Pose p{};p.score=conf;p.box={l,t,r-l,bot-t};
  for(int k=0;k<K;k++){
   float kx=at(i,keypointOffset+k*3),ky=at(i,keypointOffset+k*3+1),kc=at(i,keypointOffset+k*3+2);
   p.p[k]={std::clamp((kx-px)/scale,0.f,(float)(im.cols-1)),std::clamp((ky-py)/scale,0.f,(float)(im.rows-1))};
   p.c[k]=std::isfinite(kc)?kc:0.f;
  }
  candidates.push_back(p);
 }
 static std::atomic<bool> parserStatsLogged{false};
 if(!parserStatsLogged.exchange(true)){char msg[192];std::snprintf(msg,sizeof(msg),"Pose parser: %d rows above confidence threshold, %d valid boxes, %zu candidates.",scoreAccepted,validBoxes,candidates.size());logMessage("INFO",msg);}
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
 char perf[32];std::snprintf(perf,sizeof(perf),"FPS: %d",inferFps.load());
 cv::putText(im,perf,{7,16},cv::FONT_HERSHEY_SIMPLEX,.34,cv::Scalar(0,0,0),3,cv::LINE_AA);
 cv::putText(im,perf,{7,19},cv::FONT_HERSHEY_SIMPLEX,.48,cv::Scalar(65,245,100),1,cv::LINE_AA);
}
static void captureWorker(){
 bool captureReported=false,failureStatusReported=false;
 while(live){
  auto t=std::chrono::steady_clock::now();
  cv::Mat f;
  try{f=capture();}catch(const cv::Exception&){f.release();}catch(...){f.release();}
  if(!f.empty()){
   {
    std::lock_guard<std::mutex>g(captureLock);
    latestCapture=f.clone();
    ++captureSequence;
   }
   // Log dimensions before moving the Mat; moved-from cv::Mat reports 0x0.
   if(!captureReported){char msg[160];std::snprintf(msg,sizeof(msg),"Screen capture active: %dx%d.",f.cols,f.rows);logMessage("INFO",msg);captureReported=true;}
   // Display capture immediately; model download and warm-up run independently.
   {
    std::lock_guard<std::mutex>g(frameLock);
    displayFrame=f;
   }
   failureStatusReported=false;
   if(wnd)InvalidateRect(wnd,nullptr,FALSE);
  }else{
   if(captureReported){logMessage("ERROR","Screen capture stopped returning frames.");captureReported=false;}
   if(!failureStatusReported){setStatus(L"Screen capture unavailable — check that the desktop is unlocked.");failureStatusReported=true;}
  }
  auto elapsed=std::chrono::steady_clock::now()-t;
  auto wait=std::chrono::milliseconds(25)-std::chrono::duration_cast<std::chrono::milliseconds>(elapsed);
  if(wait.count()>0)std::this_thread::sleep_for(wait);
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
  auto dir=exeDir();logWide("INFO",L"Executable directory: "+dir.wstring());fs::path model=dir/L"fortnite-pose.onnx";
  if(!fs::exists(model)||fs::file_size(model)<1000000){model=dir/L"yolo26s-pose.onnx";setStatus(L"Fortnite pose model not found — using general pose model…");}else{setStatus(L"Loading Fortnite-trained pose model…");}
  logWide("INFO",L"Selected pose model: "+model.wstring());
  if(!getModel(model,DEFAULT_MODEL_URL)){logMessage("ERROR","Pose model download failed.");setStatus(L"Pose model download failed — check internet.");return;}
  logMessage("INFO","Pose model file is present; creating ONNX Runtime session.");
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
  if(session)logMessage("INFO","DirectML GPU execution provider initialized.");
  if(!session){
   logMessage("WARN","DirectML initialization failed; falling back to CPU.");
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
   try{logMessage("INFO","Loading optional Fortnite object detector sidecar.");Ort::SessionOptions detOptions;detOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    detOptions.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);detOptions.SetIntraOpNumThreads(1);detOptions.SetInterOpNumThreads(1);
    fortniteSession=std::make_unique<Ort::Session>(env,fortnitePath.c_str(),detOptions);logMessage("INFO","Fortnite object detector loaded.");
   }catch(const Ort::Exception&e){logWide("ERROR",std::wstring(e.what(),e.what()+std::strlen(e.what())));fortniteSession.reset();}
  }else logMessage("INFO","Optional fortnite-skin-detector.onnx not found; object-box detection is disabled.");
  // Warm up once so the first visible frame does not pay the model initialization cost.
  cv::Mat warm(inputSize,inputSize,CV_8UC3,cv::Scalar(114,114,114));
  (void)runPose(*session,warm);
  setStatus(gpuActive?L"Live - DirectML GPU acceleration":L"Live - ONNX Runtime CPU fallback");
  uint64_t seen=0;int completed=0,detectorTick=0;std::vector<BoxDetection> latestDetections;auto fpsWindow=std::chrono::steady_clock::now();auto diagnosticWindow=fpsWindow;
  while(live){cv::Mat f;uint64_t seq=0;{std::lock_guard<std::mutex>g(captureLock);seq=captureSequence;if(seq!=seen&&!latestCapture.empty())f=latestCapture.clone();}
   if(f.empty()){std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;}
   seen=seq;auto t=std::chrono::steady_clock::now();auto poses=smoothPoses(runPose(*session,f));
   if(fortniteSession&&((detectorTick++%3)==0)){try{latestDetections=runObjectDetector(*fortniteSession,f);}catch(const Ort::Exception&){latestDetections.clear();}}
   latency=(int)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-t).count();
   ++completed;auto now=std::chrono::steady_clock::now();if(now-fpsWindow>=std::chrono::seconds(1)){
    inferFps=completed;completed=0;fpsWindow=now;
   }
   if(now-diagnosticWindow>=std::chrono::seconds(5)){
    char msg[256];std::snprintf(msg,sizeof(msg),"Inference: %d FPS, %d ms, %zu pose(s), %zu object box(es).",inferFps.load(),latency.load(),poses.size(),latestDetections.size());logMessage("INFO",msg);diagnosticWindow=now;
   }
   {std::lock_guard<std::mutex>g(frameLock);displayFrame=std::move(f);displayPoses=std::move(poses);displayDetections=latestDetections;}
   if(wnd)InvalidateRect(wnd,nullptr,FALSE);
  }
 }catch(const Ort::Exception&e){std::string msg=e.what();logMessage("ERROR",msg.c_str());std::wstring ws(msg.begin(),msg.end());setStatus(L"ONNX Runtime error: "+ws);}
 catch(const cv::Exception&e){std::string msg=e.what();logMessage("ERROR",msg.c_str());std::wstring ws(msg.begin(),msg.end());setStatus(L"Vision error: "+ws);}
 catch(const std::exception&e){logMessage("FATAL",e.what());setStatus(L"Unexpected native error");}
 catch(...){logMessage("FATAL","Unknown native exception.");setStatus(L"Unexpected native error");}
}
static void paint(HWND h,HDC dc){
 RECT rc{};GetClientRect(h,&rc);int width=rc.right-rc.left,height=rc.bottom-rc.top;
 if(width<=0||height<=0)return;
 // Render off-screen and blit once. Painting directly to the window caused
 // visible black/white flashes on every capture/inference invalidation.
 HDC back=CreateCompatibleDC(dc);if(!back)return;
 HBITMAP bitmap=CreateCompatibleBitmap(dc,width,height);if(!bitmap){DeleteDC(back);return;}
 HGDIOBJ oldBitmap=SelectObject(back,bitmap);
 FillRect(back,&rc,(HBRUSH)GetStockObject(BLACK_BRUSH));
 cv::Mat frame;std::vector<Pose> poses;std::vector<BoxDetection> detections;
 {std::lock_guard<std::mutex>g(frameLock);if(!displayFrame.empty())frame=displayFrame.clone();poses=displayPoses;detections=displayDetections;}
 RECT box{5,5,width-5,height-5};int bw=box.right-box.left,bh=box.bottom-box.top;
 if(!frame.empty()&&bw>0&&bh>0){
  double scale=std::min(bw/(double)frame.cols,bh/(double)frame.rows);
  int dw=std::max(1,(int)std::lround(frame.cols*scale)),dh=std::max(1,(int)std::lround(frame.rows*scale));
  int dx=box.left+(bw-dw)/2,dy=box.top+(bh-dh)/2;
  cv::Mat view;cv::resize(frame,view,cv::Size(dw,dh),0,0,scale<1.0?cv::INTER_AREA:cv::INTER_CUBIC);
  drawPreview(view,poses,detections,(float)dw/frame.cols,(float)dh/frame.rows);
  int stride=(dw*3+3)&~3;std::vector<unsigned char>dib((size_t)stride*dh,0);
  for(int y=0;y<dh;y++)memcpy(dib.data()+(size_t)y*stride,view.ptr(y),(size_t)dw*3);
  BITMAPINFO bi{};bi.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);bi.bmiHeader.biWidth=dw;bi.bmiHeader.biHeight=-dh;bi.bmiHeader.biPlanes=1;bi.bmiHeader.biBitCount=24;bi.bmiHeader.biCompression=BI_RGB;
  SetStretchBltMode(back,HALFTONE);SetBrushOrgEx(back,0,0,nullptr);
  StretchDIBits(back,dx,dy,dw,dh,0,0,dw,dh,dib.data(),&bi,DIB_RGB_COLORS,SRCCOPY);
  HPEN pen=CreatePen(PS_SOLID,1,RGB(70,190,220));HGDIOBJ oldPen=SelectObject(back,pen);HGDIOBJ oldBrush=SelectObject(back,GetStockObject(HOLLOW_BRUSH));
  Rectangle(back,dx-1,dy-1,dx+dw+1,dy+dh+1);SelectObject(back,oldBrush);SelectObject(back,oldPen);DeleteObject(pen);
 }else{
  SetBkMode(back,TRANSPARENT);SetTextColor(back,RGB(220,230,240));
  const wchar_t*msg=L"Starting screen capture…";TextOutW(back,12,12,msg,(int)wcslen(msg));
 }
 BitBlt(dc,0,0,width,height,back,0,0,SRCCOPY);
 SelectObject(back,oldBitmap);DeleteObject(bitmap);DeleteDC(back);
}
static LRESULT CALLBACK proc(HWND h,UINT m,WPARAM w,LPARAM l){if(m==WM_PAINT){PAINTSTRUCT p;HDC d=BeginPaint(h,&p);paint(h,d);EndPaint(h,&p);return 0;}if(m==WM_ERASEBKGND)return 1;if(m==WM_APP+1){InvalidateRect(h,nullptr,FALSE);return 0;}if(m==WM_DESTROY){live=false;PostQuitMessage(0);return 0;}return DefWindowProcW(h,m,w,l);}
int WINAPI wWinMain(HINSTANCE i,HINSTANCE,PWSTR,int show){
 initDebugConsole();
 logMessage("INFO","Application startup.");
 SetProcessDPIAware();
 // Save a clean desktop image before the preview window exists; the app window
 // is replaced with this underlay in subsequent captures to avoid self-detection.
 underlayFrame=captureRaw();
 WNDCLASSEXW c{sizeof(c)};c.lpfnWndProc=proc;c.hInstance=i;c.hCursor=LoadCursor(nullptr,IDC_ARROW);c.hbrBackground=(HBRUSH)(COLOR_WINDOW+1);c.lpszClassName=L"YuhhhhNative";RegisterClassExW(&c);
 DWORD style=WS_OVERLAPPEDWINDOW;RECT wr{0,0,380,350};AdjustWindowRect(&wr,style,FALSE);
 wnd=CreateWindowExW(0,c.lpszClassName,L"Plt",style,CW_USEDEFAULT,CW_USEDEFAULT,wr.right-wr.left,wr.bottom-wr.top,nullptr,nullptr,i,nullptr);
 if(!wnd){logMessage("FATAL","CreateWindowExW failed.");return 1;}SetWindowDisplayAffinity(wnd,WDA_EXCLUDEFROMCAPTURE);ShowWindow(wnd,show);UpdateWindow(wnd);
 logMessage("INFO","Preview window created (380x350 client target).");
 std::thread cap(captureWorker);std::thread infer(worker);MSG msg;while(GetMessageW(&msg,nullptr,0,0)>0){TranslateMessage(&msg);DispatchMessageW(&msg);}
 live=false;if(cap.joinable())cap.join();if(infer.joinable())infer.join();return 0;
}
