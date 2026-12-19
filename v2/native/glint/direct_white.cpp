// Rectangular white-component detector. No ellipse, history or ball identity.
// Borrow input read-only; own scratch/result storage until the next call.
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

struct Config {
    int threshold,minimum_peak,minimum_area,maximum_area;
    double maximum_axis_ratio,competing_ratio,competing_distance;
    int reject_border;
    double minimum_mean_excess;
};
struct Candidate {
    double x,y; int area,peak;
    double mass,ceiling_fraction,axis_ratio,radius;
    int x0,y0,x1,y1;
};
struct Result {int code,count; double milliseconds; const Candidate* candidates;};
struct Moments {
    double mass=0,x=0,y=0,cxx=0,cxy=0,cyy=0;
    int peak=0,ceiling=0;
    bool eligible=false;
};
struct Context {
    cv::Mat mask,labels,stats,centroids;
    std::vector<Moments> moments;
    std::vector<Candidate> candidates;
};
API int aim_direct_abi(){return 1;}
API int aim_direct_config_size(){return sizeof(Config);}
API int aim_direct_candidate_size(){return sizeof(Candidate);}
API int aim_direct_result_size(){return sizeof(Result);}
API const char* aim_direct_opencv(){return CV_VERSION;}
API void* aim_direct_create(){try {cv::setNumThreads(1);return new Context;}catch(...){return nullptr;}}
API void aim_direct_destroy(void* ptr){delete static_cast<Context*>(ptr);}

API int aim_direct_run(void* ptr,const uint8_t* image,int width,int height,int64_t stride,
                       const Config* cfg,Result* out){
    if(!ptr || !image || !cfg || !out || width<1 || height<1 || stride<width)return -1;
    *out=Result{};
    if(cfg->threshold<0 || cfg->threshold>=cfg->minimum_peak || cfg->minimum_peak>255 ||
       cfg->minimum_area<1 || cfg->maximum_area<cfg->minimum_area ||
       !std::isfinite(cfg->maximum_axis_ratio) || cfg->maximum_axis_ratio<1 ||
       !std::isfinite(cfg->competing_ratio) || cfg->competing_ratio<=0 || cfg->competing_ratio>1 ||
       !std::isfinite(cfg->competing_distance) || cfg->competing_distance<=0 ||
       (cfg->reject_border!=0 && cfg->reject_border!=1) ||
       !std::isfinite(cfg->minimum_mean_excess) || cfg->minimum_mean_excess<0 ||
       cfg->minimum_mean_excess>256-cfg->threshold)return -2;
    auto& c=*static_cast<Context*>(ptr);
    const auto begin=std::chrono::steady_clock::now();c.candidates.clear();
    auto finish=[&](int code){
        out->code=code;out->count=static_cast<int>(c.candidates.size());
        out->candidates=c.candidates.empty()?nullptr:c.candidates.data();
        out->milliseconds=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        return code;
    };
    try {
        cv::Mat white(height,width,CV_8U,const_cast<uint8_t*>(image),static_cast<size_t>(stride));
        cv::compare(white,cfg->threshold,c.mask,cv::CMP_GE);
        const int count=cv::connectedComponentsWithStats(c.mask,c.labels,c.stats,c.centroids,8,CV_32S);
        c.moments.assign(count,Moments{});
        for(int i=1;i<count;i++){
            const int* s=c.stats.ptr<int>(i);
            c.moments[i].eligible=s[4]>=cfg->minimum_area && s[4]<=cfg->maximum_area &&
                (!cfg->reject_border || (s[0]!=0 && s[1]!=0 && s[0]+s[2]!=width && s[1]+s[3]!=height));
        }
        for(int y=0;y<height;y++){
            const auto* row=white.ptr<uint8_t>(y);const auto* labels=c.labels.ptr<int>(y);
            for(int x=0;x<width;x++){
                const int i=labels[x];auto& m=c.moments[i];if(!m.eligible)continue;
                const int* s=c.stats.ptr<int>(i);const int value=row[x];const double weight=value-cfg->threshold+1.;
                m.mass+=weight;m.x+=(x-s[0])*weight;m.y+=(y-s[1])*weight;
                m.peak=std::max(m.peak,value);m.ceiling+=value>=250;
            }
        }
        for(int i=1;i<count;i++){
            auto& m=c.moments[i];if(!m.eligible)continue;
            m.eligible=m.peak>=cfg->minimum_peak && m.mass/c.stats.at<int>(i,4)>=cfg->minimum_mean_excess;
            if(m.eligible){m.x/=m.mass;m.y/=m.mass;}
        }
        // Central moments match the reference's stable evaluation, rather than
        // subtracting large raw second moments from nearly equal numbers.
        for(int y=0;y<height;y++){
            const auto* row=white.ptr<uint8_t>(y);const auto* labels=c.labels.ptr<int>(y);
            for(int x=0;x<width;x++){
                const int i=labels[x];auto& m=c.moments[i];if(!m.eligible)continue;
                const int* s=c.stats.ptr<int>(i);
                const double dx=x-s[0]-m.x,dy=y-s[1]-m.y,weight=row[x]-cfg->threshold+1.;
                m.cxx+=weight*dx*dx;m.cxy+=weight*dx*dy;m.cyy+=weight*dy*dy;
            }
        }
        for(int i=1;i<count;i++){
            const auto& m=c.moments[i];if(!m.eligible)continue;
            const double a=m.cxx/m.mass,b=m.cxy/m.mass,d=m.cyy/m.mass;
            const double disc=std::hypot(a-d,2*b),lo=(a+d-disc)/2,hi=(a+d+disc)/2;
            const double ratio=std::sqrt((hi+.25)/(lo+.25));
            if(ratio>cfg->maximum_axis_ratio)continue;
            const int* s=c.stats.ptr<int>(i);const int area=s[4];
            c.candidates.push_back(Candidate{m.x+s[0],m.y+s[1],area,m.peak,m.mass,
                double(m.ceiling)/area,ratio,std::sqrt(area/CV_PI),s[0],s[1],s[0]+s[2],s[1]+s[3]});
        }
        std::stable_sort(c.candidates.begin(),c.candidates.end(),[](const Candidate& a,const Candidate& b){return a.mass>b.mass;});
        if(c.candidates.empty())return finish(2);
        const auto& best=c.candidates[0];
        for(size_t i=1;i<c.candidates.size();i++){
            const auto& q=c.candidates[i];
            if(q.mass>=cfg->competing_ratio*best.mass && std::hypot(q.x-best.x,q.y-best.y)>cfg->competing_distance)return finish(3);
        }
        return finish(1);
    }catch(...){return -3;}
}
