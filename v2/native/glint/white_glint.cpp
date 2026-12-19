// Frozen white-glint semantics in one CPU call. Input is borrowed read-only.
// One context per concurrent caller; result memory lives until its next run.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
struct Config {int threshold, minimum_peak; double inner_fraction; int minimum_area; double maximum_area_fraction; int close_kernel; double competing_ratio, competing_distance;};
struct Candidate {double x,y; int area,peak; double mass,ceiling_fraction,axis_ratio,radius; int x0,y0,x1,y1;};
struct Result {int code,peak,count; double milliseconds; const Candidate* candidates;};
struct Moments {int area=0,peak=0,ceiling=0; double mass=0,x=0,y=0,cxx=0,cxy=0,cyy=0; bool eligible=false;};
struct Context {cv::Mat white,support,raw,mask,labels,stats,centroids; std::vector<Moments> sums; std::vector<Candidate> candidates;};
API int aim_glint_abi(){return 1;}
API int aim_glint_config_size(){return sizeof(Config);}
API int aim_glint_candidate_size(){return sizeof(Candidate);}
API int aim_glint_result_size(){return sizeof(Result);}
API const char* aim_glint_opencv(){return CV_VERSION;}
API void* aim_glint_create(){try {cv::setNumThreads(1);return new Context;} catch (...) {return nullptr;}}
API void aim_glint_destroy(void* ptr){delete static_cast<Context*>(ptr);}
API int aim_glint_run(void* ptr,const uint8_t* image,int width,int height,int64_t row_stride,int64_t pixel_stride,const double* box,const Config* cfg,Result* out){
    if(!ptr || !image || width<1 || height<1 || row_stride<width*pixel_stride || pixel_stride<3 || !cfg || !out)return -1;
    auto& c=*static_cast<Context*>(ptr);auto start=std::chrono::steady_clock::now();c.candidates.clear();
    auto finish=[&](int code,int peak=-1){out->code=code;out->peak=peak;out->count=static_cast<int>(c.candidates.size());out->candidates=c.candidates.empty()?nullptr:c.candidates.data();out->milliseconds=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return code;};
    try {
        if(!box)return finish(2);
        for(int k=0;k<4;k++)if(!std::isfinite(box[k]))return finish(3);
        if(box[2]<=box[0] || box[3]<=box[1])return finish(3);
        double cx=(box[0]+box[2])/2,cy=(box[1]+box[3])/2,bw=box[2]-box[0],bh=box[3]-box[1];
        if(!(cx>=0 && cx<width && cy>=0 && cy<height) || !std::isfinite(bw) || !std::isfinite(bh))return finish(4);
        if(!std::isfinite(cfg->inner_fraction) || !std::isfinite(cfg->maximum_area_fraction) || !std::isfinite(cfg->competing_ratio) || !std::isfinite(cfg->competing_distance) || cfg->threshold<0 || cfg->threshold>=cfg->minimum_peak || cfg->minimum_peak>255 || cfg->inner_fraction<=0 || cfg->inner_fraction>.5 || cfg->minimum_area<1 || cfg->maximum_area_fraction<=0 || cfg->maximum_area_fraction>=1 || (cfg->close_kernel!=1 && cfg->close_kernel!=3) || cfg->competing_ratio<=0 || cfg->competing_ratio>1 || cfg->competing_distance<=0)return -2;
        int x0=static_cast<int>(std::max(0.,std::floor(box[0]))),y0=static_cast<int>(std::max(0.,std::floor(box[1])));
        int x1=static_cast<int>(std::min(double(width),std::ceil(box[2]))),y1=static_cast<int>(std::min(double(height),std::ceil(box[3])));
        if(x1<=x0 || y1<=y0)return finish(4);
        int w=x1-x0,h=y1-y0,peak=0;c.white.create(h,w,CV_8U);c.support.create(h,w,CV_8U);c.raw.create(h,w,CV_8U);
        for(int y=0;y<h;y++){
            auto* wh=c.white.ptr<uint8_t>(y);auto* su=c.support.ptr<uint8_t>(y);auto* ra=c.raw.ptr<uint8_t>(y);const uint8_t* im=image+int64_t(y0+y)*row_stride+int64_t(x0)*pixel_stride;
            for(int x=0;x<w;x++){
                uint8_t v=std::min({im[x*pixel_stride],im[x*pixel_stride+1],im[x*pixel_stride+2]});
                double dx=(x+x0-cx)/(cfg->inner_fraction*bw),dy=(y+y0-cy)/(cfg->inner_fraction*bh);
                bool inside=dx*dx+dy*dy<=1.;wh[x]=v;su[x]=uint8_t(inside);ra[x]=uint8_t(inside && v>=cfg->threshold);if(inside)peak=std::max(peak,int(v));
            }
        }
        if(peak<cfg->minimum_peak)return finish(5,peak);
        if(cfg->close_kernel==3){if(c.mask.data==c.raw.data)c.mask.release();cv::morphologyEx(c.raw,c.mask,cv::MORPH_CLOSE,cv::Mat::ones(3,3,CV_8U));cv::bitwise_and(c.mask,c.support,c.mask);}else c.mask=c.raw;
        int n=cv::connectedComponentsWithStats(c.mask,c.labels,c.stats,c.centroids,8,CV_32S);c.sums.assign(n,Moments{});
        for(int y=0;y<h;y++){
            const auto* raw=c.raw.ptr<uint8_t>(y);const auto* lab=c.labels.ptr<int>(y);const auto* white=c.white.ptr<uint8_t>(y);
            for(int x=0;x<w;x++)if(raw[x]){auto& m=c.sums[lab[x]];int v=white[x];double weight=v-cfg->threshold+1.;m.area++;m.peak=std::max(m.peak,v);m.ceiling+=v>=250;m.mass+=weight;m.x+=(x+x0)*weight;m.y+=(y+y0)*weight;}
        }
        for(int i=1;i<n;i++){auto& m=c.sums[i];if(m.area>=cfg->minimum_area && m.area<=cfg->maximum_area_fraction*bw*bh && m.peak>=cfg->minimum_peak){m.eligible=true;m.x/=m.mass;m.y/=m.mass;}}
        for(int y=0;y<h;y++){
            const auto* raw=c.raw.ptr<uint8_t>(y);const auto* lab=c.labels.ptr<int>(y);const auto* white=c.white.ptr<uint8_t>(y);
            for(int x=0;x<w;x++)if(raw[x]){auto& m=c.sums[lab[x]];if(!m.eligible)continue;double dx=x+x0-m.x,dy=y+y0-m.y,weight=white[x]-cfg->threshold+1.;m.cxx+=weight*dx*dx;m.cxy+=weight*dx*dy;m.cyy+=weight*dy*dy;}
        }
        for(int i=1;i<n;i++){
            auto& m=c.sums[i];if(!m.eligible)continue;double a=m.cxx/m.mass,b=m.cxy/m.mass,d=m.cyy/m.mass;
            double disc=std::sqrt((a-d)*(a-d)+4*b*b),lo=(a+d-disc)/2,hi=(a+d+disc)/2,ratio=std::sqrt((hi+.25)/(lo+.25));if(ratio>6)continue;
            const int* s=c.stats.ptr<int>(i);c.candidates.push_back(Candidate{m.x,m.y,m.area,m.peak,m.mass,double(m.ceiling)/m.area,ratio,std::sqrt(m.area/CV_PI),x0+s[0],y0+s[1],x0+s[0]+s[2],y0+s[1]+s[3]});
        }
        std::stable_sort(c.candidates.begin(),c.candidates.end(),[](const Candidate& a,const Candidate& b){return a.mass>b.mass;});
        if(c.candidates.empty())return finish(6,peak);
        const auto& best=c.candidates[0];
        for(size_t i=1;i<c.candidates.size();i++){const auto& q=c.candidates[i];double dx=q.x-best.x,dy=q.y-best.y;if(q.mass>=cfg->competing_ratio*best.mass && std::sqrt(dx*dx+dy*dy)>cfg->competing_distance)return finish(7,peak);}
        return finish(1,peak);
    } catch (...) {return -3;}
}
