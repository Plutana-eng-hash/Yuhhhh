#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wininet.h>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <atomic>
#include <thread>
#include <mutex>
#include <vector>
#include <string>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>

namespace fs=std::filesystem;
static constexpr int S=640, K=17;
static const int EDGES[][2]={{5,6},{5,7},{7,9},{6,8},{8,10},{5,11},{6,12},{11,12},{11,13},{13,15},{12,14},{14,16},{0,1},{0,2},{1,3},{2,4}};
struct Pose{cv::Rect box;cv::Point2f p[K];float c[K]{};float score=0.f;};
static std::atomic<bool> live{true}; static std::mutex frameLock,statusLock;
static cv::Mat displayFrame,underlayFrame; static std::vector<Pose> displayPoses; static std::wstring status=L"Starting…"; static std::atomic<int> latency{0}; static HWND wnd=nullptr;

static void setStatus(const std::wstring&s){{std::lock_guard<std::mutex>g(statusLock);status=s;}if(wnd)PostMessageW(wnd,WM_APP+1,0,0);}
static std::wstring getStatus(){std::lock_guard<std::mutex>g(statusLock);return status;}
static fs::path exeDir(){wchar_t p[MAX_PATH]{};GetModuleFileNameW(nullptr,p,MAX_PATH);return fs::path(p).parent_path();}
static bool getModel(const fs::path&p){
 if(fs::exists(p)&&fs::file_size(p)>1000000)return true;
 setStatus(L"Downloading human pose model…");
 HINTERNET h=InternetOpenW(L"Yuhhhh/1.0",INTERNET_OPEN_TYPE_PRECONFIG,nullptr,nullptr,0);if(!h)return false;
 HINTERNET u=InternetOpenUrlW(h,L"https://huggingface.co/prithivMLmods/YOLO26-ONNX/resolve/main/yolo26n-pose/yolo26n-pose.onnx",nullptr,0,INTERNET_FLAG_RELOAD|INTERNET_FLAG_SECURE,0);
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
static std::vector<Pose> runPose(cv::dnn::Net&net,const cv::Mat&im){
 const float scale=std::min(S/(float)im.cols,S/(float)im.rows);
 int nw=std::max(1,(int)std::round(im.cols*scale)),nh=std::max(1,(int)std::round(im.rows*scale));
 int px=(S-nw)/2,py=(S-nh)/2;
 cv::Mat canvas(S,S,CV_8UC3,cv::Scalar(114,114,114)),rs;
 cv::resize(im,rs,{nw,nh},0,0,cv::INTER_LINEAR);rs.copyTo(canvas({px,py,nw,nh}));
 cv::Mat blob=cv::dnn::blobFromImage(canvas,1.0/255.0,{S,S},{},true,false);
 net.setInput(blob);cv::Mat o=net.forward();std::vector<Pose> candidates,kept;
 if(o.dims!=3||o.type()!=CV_32F)return kept;
 const bool channelFirst=(o.size[1]==56);
 const int rows=channelFirst?o.size[2]:o.size[1],cols=channelFirst?o.size[1]:o.size[2];
 if(cols<56||rows<=0)return kept;
 auto at=[&](int row,int col)->float{return channelFirst?o.ptr<float>(0,col)[row]:o.ptr<float>(0,row)[col];};
 for(int i=0;i<rows;i++){
  float conf=at(i,4);if(!std::isfinite(conf)||conf<0.32f)continue;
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
 for(const auto&p:candidates){bool overlap=false;for(const auto&q:kept)if(iou(p.box,q.box)>.45f){overlap=true;break;}if(!overlap)kept.push_back(p);if(kept.size()>=12)break;}
 return kept;
}
static void drawPreview(cv::Mat&im,const std::vector<Pose>&poses,float sx,float sy){
 auto point=[&](const cv::Point2f&p){return cv::Point(cvRound(p.x*sx),cvRound(p.y*sy));};
 for(const auto&p:poses){
  cv::Rect r(cvRound(p.box.x*sx),cvRound(p.box.y*sy),std::max(1,cvRound(p.box.width*sx)),std::max(1,cvRound(p.box.height*sy)));
  cv::rectangle(im,r,cv::Scalar(45,235,70),1,cv::LINE_AA);
  for(const auto&e:EDGES){int a=e[0],b=e[1];if(p.c[a]>.25f&&p.c[b]>.25f){
   cv::line(im,point(p.p[a]),point(p.p[b]),cv::Scalar(40,235,70),2,cv::LINE_AA);
  }}
  if(p.c[0]>.25f)cv::circle(im,point(p.p[0]),std::clamp(cvRound(p.box.width*sx/20.f),3,8),cv::Scalar(40,235,70),1,cv::LINE_AA);
  for(int k=0;k<K;k++)if(p.c[k]>.25f){cv::Point q=point(p.p[k]);cv::circle(im,q,3,cv::Scalar(0,245,255),-1,cv::LINE_AA);cv::circle(im,q,4,cv::Scalar(20,30,10),1,cv::LINE_AA);}
 }
 cv::putText(im,"PEOPLE: "+std::to_string(poses.size()),{7,17},cv::FONT_HERSHEY_SIMPLEX,.42,cv::Scalar(0,0,0),2,cv::LINE_AA);
 cv::putText(im,"PEOPLE: "+std::to_string(poses.size()),{7,17},cv::FONT_HERSHEY_SIMPLEX,.42,cv::Scalar(65,245,100),1,cv::LINE_AA);
}
static void worker(){
 try{auto model=exeDir()/L"yolo26n-pose.onnx";if(!getModel(model)){setStatus(L"Model download failed — check internet.");return;}
 cv::setNumThreads(std::clamp((int)std::thread::hardware_concurrency(),1,6));auto net=cv::dnn::readNetFromONNX(model.string());net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);setStatus(L"Live • CPU inference • Human pose ready");
 while(live){auto t=std::chrono::steady_clock::now();cv::Mat f=capture();if(f.empty()){std::this_thread::sleep_for(std::chrono::milliseconds(100));continue;}auto poses=runPose(net,f);latency=(int)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-t).count();{std::lock_guard<std::mutex>g(frameLock);displayFrame=std::move(f);displayPoses=std::move(poses);}if(latency<40)std::this_thread::sleep_for(std::chrono::milliseconds(40-latency));if(wnd)InvalidateRect(wnd,nullptr,FALSE);}
 }catch(const cv::Exception&e){std::wstring s(e.what(),e.what()+strlen(e.what()));setStatus(L"Vision error: "+s);}catch(...){setStatus(L"Unexpected native error");}}
static void paint(HWND h,HDC dc){
 RECT rc{};GetClientRect(h,&rc);FillRect(dc,&rc,(HBRUSH)GetStockObject(BLACK_BRUSH));
 cv::Mat frame;std::vector<Pose> poses;
 {std::lock_guard<std::mutex>g(frameLock);if(!displayFrame.empty())frame=displayFrame.clone();poses=displayPoses;}
 RECT box{5,5,rc.right-5,rc.bottom-5};int bw=box.right-box.left,bh=box.bottom-box.top;
 if(frame.empty()){SetBkMode(dc,TRANSPARENT);SetTextColor(dc,RGB(220,230,240));const wchar_t*msg=L"Starting screen capture…";TextOutW(dc,12,12,msg,(int)wcslen(msg));return;}
 double scale=std::min(bw/(double)frame.cols,bh/(double)frame.rows);
 int dw=std::max(1,(int)std::lround(frame.cols*scale)),dh=std::max(1,(int)std::lround(frame.rows*scale));
 int dx=box.left+(bw-dw)/2,dy=box.top+(bh-dh)/2;
 cv::Mat view;cv::resize(frame,view,cv::Size(dw,dh),0,0,scale<1.0?cv::INTER_AREA:cv::INTER_CUBIC);
 drawPreview(view,poses,(float)dw/frame.cols,(float)dh/frame.rows);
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
 std::thread t(worker);MSG msg;while(GetMessageW(&msg,nullptr,0,0)>0){TranslateMessage(&msg);DispatchMessageW(&msg);}
 live=false;if(t.joinable())t.join();return 0;
}
