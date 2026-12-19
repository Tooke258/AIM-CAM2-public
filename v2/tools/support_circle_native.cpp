// C ABI image-ring refinement; no OpenCV objects cross the ABI boundary.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <mutex>
#include <vector>

struct AimCircleCandidate { double x,y,r,coverage,p95,condition,score; int sectors; };
struct AimCircleResult { int code,count; double milliseconds,spread; AimCircleCandidate candidates[8]; };
extern "C" int aim_support_version(){return 1;}
extern "C" int aim_support_result_size(){return sizeof(AimCircleResult);}

namespace {
constexpr int Angles=128,Offsets=21;
struct Ridges { std::vector<cv::Point2d> points; std::vector<int> ids; };
double percentile(std::vector<double> a){
    std::sort(a.begin(),a.end()); double k=(a.size()-1)*.95; int lo=int(k),hi=std::min(lo+1,int(a.size())-1);
    return a[lo]+(a[hi]-a[lo])*(k-lo);
}
Ridges ridges(const cv::Mat& gx,const cv::Mat& gy,const cv::Vec3d& state,
              const std::array<float,Angles>& ux,const std::array<float,Angles>& uy){
    cv::Mat mx(Angles,Offsets,CV_32F),my(Angles,Offsets,CV_32F),a,b;
    for(int i=0;i<Angles;++i)for(int j=0;j<Offsets;++j){
        double radius=state[2]+(-2.5f+j*.25f);
        mx.at<float>(i,j)=float(state[0]+double(ux[i])*radius);
        my.at<float>(i,j)=float(state[1]+double(uy[i])*radius);
    }
    cv::remap(gx,a,mx,my,cv::INTER_LINEAR,cv::BORDER_CONSTANT);
    cv::remap(gy,b,mx,my,cv::INTER_LINEAR,cv::BORDER_CONSTANT);
    Ridges out;out.points.reserve(Angles);out.ids.reserve(Angles);
    for(int i=0;i<Angles;++i){
        std::array<float,Offsets> g{},align{};
        for(int j=0;j<Offsets;++j){
            float x=a.at<float>(i,j),y=b.at<float>(i,j);
            g[j]=std::abs(x*ux[i]+y*uy[i]);
            align[j]=g[j]/std::max(std::sqrt(x*x+y*y),1.f);
        }
        int best=-1;float bestCost=1e6f;
        for(int j=1;j<Offsets-1;++j){
            if(g[j]>=g[j-1]&&g[j]>g[j+1]&&g[j]>=28&&align[j]>=.8f){
                float cost=std::abs(-2.5f+j*.25f)+.001f/(g[j]+1.f);
                if(cost<bestCost){bestCost=cost;best=j;}
            }
        }
        if(best<0)continue;
        float denominator=g[best-1]-2*g[best]+g[best+1],shift=0;
        if(std::abs(denominator)>1e-6f)shift=.5f*(g[best-1]-g[best+1])/denominator;
        shift=std::clamp(shift,-.5f,.5f);
        double radius=state[2]+(-2.5f+best*.25f)+double(shift*.25f);
        out.points.emplace_back(state[0]+double(ux[i])*radius,state[1]+double(uy[i])*radius);
        out.ids.push_back(i);
    }
    return out;
}
}

static int refine_impl(const unsigned char* data,int width,int height,int stride,
                       double sx,double sy,int low,int high,double search,double previousRadius,AimCircleResult* output){
    if(!output)return -1;
    *output={};
    auto started=std::chrono::steady_clock::now();
    auto finish=[&](int code){output->code=code;output->milliseconds=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();return code;};
    if(!data||width<=0||height<=0||stride<width||!std::isfinite(sx)||!std::isfinite(sy)||
       !std::isfinite(search)||search<=0||low<4||high<=low)return finish(-1);
    try{
        static std::once_flag threads;std::call_once(threads,[]{cv::setNumThreads(1);});
        int half=int(std::ceil(high+search+5));
        int x0=std::max(0,int(std::nearbyint(sx))-half),y0=std::max(0,int(std::nearbyint(sy))-half);
        int x1=std::min(width,int(std::nearbyint(sx))+half+1),y1=std::min(height,int(std::nearbyint(sy))+half+1);
        if(x1-x0<12||y1-y0<12)return finish(2);
        cv::Mat frame(height,width,CV_8UC1,const_cast<unsigned char*>(data),stride);
        cv::Mat patch=frame(cv::Rect(x0,y0,x1-x0,y1-y0)).clone(),smooth,gx,gy;
        cv::GaussianBlur(patch,smooth,{3,3},.8);
        cv::Sobel(smooth,gx,CV_32F,1,0,3);cv::Sobel(smooth,gy,CV_32F,0,1,3);
        std::vector<cv::Vec3f> initial;
        if(previousRadius>0){
            if(previousRadius<low||previousRadius>high)return finish(-1);
            initial.emplace_back(float(sx-x0),float(sy-y0),float(previousRadius));
        }else{
            cv::HoughCircles(smooth,initial,cv::HOUGH_GRADIENT,1,16,100,20,low,high);
        }
        if(initial.empty())return finish(3);
        std::array<float,Angles> ux{},uy{};
        for(int i=0;i<Angles;++i){float t=float(i)*float(2*CV_PI/Angles);ux[i]=std::cos(t);uy[i]=std::sin(t);}
        std::vector<AimCircleCandidate> candidates;
        for(size_t n=0;n<std::min(size_t(8),initial.size());++n){
            const auto& p=initial[n];
            if(std::abs(p[0]+x0-sx)>search||std::abs(p[1]+y0-sy)>search)continue;
            cv::Vec3d start(p[0],p[1],p[2]),state=start;bool valid=true;double condition=0;
            for(int iteration=0;iteration<6;++iteration){
                auto edge=ridges(gx,gy,state,ux,uy);
                if(edge.points.size()<Angles*.55){valid=false;break;}
                cv::Matx33d normal=cv::Matx33d::zeros();cv::Vec3d rhs(0,0,0);
                for(auto q:edge.points){
                    cv::Point2d v(state[0]-q.x,state[1]-q.y);double d=cv::norm(v),e=d-state[2];
                    double weight=std::pow(std::max(0.,1-std::pow(e/1.5,2)),2);
                    cv::Vec3d j(v.x/std::max(d,1.),v.y/std::max(d,1.),-1);
                    for(int a=0;a<3;++a){rhs[a]-=j[a]*weight*e;for(int b=0;b<3;++b)normal(a,b)+=j[a]*weight*j[b];}
                }
                cv::Vec3d eigen;cv::eigen(normal,eigen);
                condition=eigen[2]>0?eigen[0]/eigen[2]:1e99;
                cv::Vec3d change;
                if(condition>80||!cv::solve(normal,rhs,change,cv::DECOMP_LU)){valid=false;break;}
                state+=change;
                if(std::hypot(state[0]-start[0],state[1]-start[1])>4||std::abs(state[2]-start[2])>3){valid=false;break;}
                if(cv::norm(change)<.01)break;
            }
            if(!valid)continue;
            if(state[2]<low||state[2]>high)continue;
            auto edge=ridges(gx,gy,state,ux,uy);std::vector<double> residual;std::array<int,8> sectors{};
            for(size_t i=0;i<edge.points.size();++i){
                double e=std::abs(std::hypot(edge.points[i].x-state[0],edge.points[i].y-state[1])-state[2]);
                if(e<=1.25){residual.push_back(e);++sectors[edge.ids[i]/(Angles/8)];}
            }
            double coverage=double(residual.size())/Angles;int count=0;
            for(int countInSector:sectors)count+=countInSector>=Angles/16;
            if(coverage<.60||count<6)continue;
            double p95=percentile(residual);
            candidates.push_back({state[0]+x0,state[1]+y0,state[2],coverage,p95,condition,coverage-.08*p95,count});
        }
        if(candidates.empty())return finish(4);
        std::stable_sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){return a.score>b.score;});
        output->count=int(candidates.size());
        for(size_t i=0;i<candidates.size();++i){
            output->candidates[i]=candidates[i];
            if(candidates[i].score>=candidates[0].score-.05)
                output->spread=std::max(output->spread,std::hypot(candidates[i].x-candidates[0].x,candidates[i].y-candidates[0].y));
        }
        return finish(output->spread<=2?1:5);
    }catch(...){return finish(-2);}
}

extern "C" int aim_support_refine(const unsigned char* data,int width,int height,int stride,
                                  double sx,double sy,int low,int high,double search,AimCircleResult* output){
    return refine_impl(data,width,height,stride,sx,sy,low,high,search,0,output);
}
extern "C" int aim_support_track(const unsigned char* data,int width,int height,int stride,
                                 double sx,double sy,int low,int high,double search,double radius,AimCircleResult* output){
    return refine_impl(data,width,height,stride,sx,sy,low,high,search,radius,output);
}
