// CPU-only C ABI. No OpenCV/Python objects cross the library boundary.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>
#include "tracking_cpu.h"
AIM_API int aim_tracking_abi_version(){return 4;}
AIM_API int aim_tracking_result_size(){return sizeof(AimResult);}
AIM_API const char* aim_tracking_opencv_version(){return CV_VERSION;}
AIM_API void aim_tracking_set_threads(int count){cv::setNumThreads(count);}

// Diagnostic hook for isolating OpenCV filtering from the numerical port.
AIM_API int aim_tracking_prepare_patch(const unsigned char* data,int width,int height,int stride,
    unsigned char* smooth_out,float* gx_out,float* gy_out){
    if(!data||!smooth_out||!gx_out||!gy_out||width<=0||height<=0||stride<width)return -1;
    try{
        cv::Mat input(height,width,CV_8UC1,const_cast<unsigned char*>(data),stride);
        cv::Mat smooth(height,width,CV_8UC1,smooth_out),gx(height,width,CV_32F,gx_out),gy(height,width,CV_32F,gy_out);
        cv::GaussianBlur(input,smooth,{3,3},.8);
        cv::Sobel(smooth,gx,CV_32F,1,0,3);cv::Sobel(smooth,gy,CV_32F,0,1,3);
        return 0;
    }catch(...){return -2;}
}

namespace {
constexpr int Angles=128,Offsets=21;
struct Ridges {std::vector<cv::Point2d> points;std::vector<int> ids;};
double quantile(std::vector<double> a,double q){
    std::sort(a.begin(),a.end());double k=(a.size()-1)*q;
    int lo=int(k),hi=std::min(lo+1,int(a.size())-1);
    return a[lo]+(a[hi]-a[lo])*(k-lo);
}
double condition(const cv::Matx33d& normal){
    cv::SVD svd(cv::Mat(normal),cv::SVD::NO_UV);
    double low=svd.w.at<double>(2);
    return low>0?svd.w.at<double>(0)/low:std::numeric_limits<double>::infinity();
}
// Preserve the floating-coordinate bilinear sampling of the Python OpenCV 5
// baseline. OpenCV 4's INTER_LINEAR quantizes these coordinates to 1/32 px.
// This is ordinary bilinear interpolation, independently implemented here.
void remap_float(const cv::Mat& image,cv::Mat& out,const cv::Mat& mx,const cv::Mat& my){
    out.create(mx.size(),CV_32F);
    auto pixel=[&](int x,int y){return x>=0&&x<image.cols&&y>=0&&y<image.rows?image.at<float>(y,x):0.f;};
    for(int row=0;row<mx.rows;++row)for(int col=0;col<mx.cols;++col){
        float x=mx.at<float>(row,col),y=my.at<float>(row,col);
        int ix=int(std::floor(x)),iy=int(std::floor(y));float fx=x-ix,fy=y-iy;
        float leftTop=pixel(ix,iy),leftBottom=pixel(ix,iy+1);
        float upper=leftTop+fx*(pixel(ix+1,iy)-leftTop);
        float lower=leftBottom+fx*(pixel(ix+1,iy+1)-leftBottom);
        out.at<float>(row,col)=upper+fy*(lower-upper);
    }
}
Ridges ridges(const cv::Mat& gx,const cv::Mat& gy,const cv::Vec3d& state,
              const float* ux,const float* uy,bool outward,float minimumStrength=28.f,int angleStride=1,int radialStride=1,bool fixedInterpolation=false){
    int rows=Angles/angleStride,cols=(Offsets-1)/radialStride+1;
    cv::Mat mx(rows,cols,CV_32F),my(rows,cols,CV_32F),a,b;
    for(int i=0;i<Angles;i+=angleStride)for(int j=0;j<cols;++j){
        double r=state[2]+double(-2.5f+j*radialStride*.25f);
        mx.at<float>(i/angleStride,j)=float(state[0]+double(ux[i])*r);
        my.at<float>(i/angleStride,j)=float(state[1]+double(uy[i])*r);
    }
    if(fixedInterpolation){
        cv::remap(gx,a,mx,my,cv::INTER_LINEAR,cv::BORDER_CONSTANT);
        cv::remap(gy,b,mx,my,cv::INTER_LINEAR,cv::BORDER_CONSTANT);
    }else{remap_float(gx,a,mx,my);remap_float(gy,b,mx,my);}
    Ridges out;out.points.reserve(Angles);out.ids.reserve(Angles);
    for(int i=0;i<Angles;i+=angleStride){
        std::array<float,Offsets> g{},alignment{};
        for(int j=0;j<cols;++j){
            float x=a.at<float>(i/angleStride,j),y=b.at<float>(i/angleStride,j);
            g[j]=x*ux[i]+y*uy[i];if(!outward)g[j]=std::abs(g[j]);
            alignment[j]=g[j]/std::max(std::sqrt(x*x+y*y),1.f);
        }
        int best=-1;float bestCost=1e6f;
        for(int j=1;j<cols-1;++j){
            if(g[j]>=g[j-1]&&g[j]>g[j+1]&&g[j]>=minimumStrength&&alignment[j]>=.8f){
                float cost=std::abs(-2.5f+j*radialStride*.25f)+.001f/(g[j]+1.f);
                if(cost<bestCost){bestCost=cost;best=j;}
            }
        }
        if(best<0)continue;
        float denominator=g[best-1]-2*g[best]+g[best+1],shift=0;
        if(std::abs(denominator)>1e-6f)shift=.5f*(g[best-1]-g[best+1])/denominator;
        shift=std::clamp(shift,-.5f,.5f);
        double radius=state[2]+double(-2.5f+best*radialStride*.25f)+double(shift*radialStride*.25f);
        out.points.emplace_back(state[0]+double(ux[i])*radius,state[1]+double(uy[i])*radius);
        out.ids.push_back(i);
    }
    return out;
}
}

AIM_API int aim_tracking_debug_ridges(const float* gx_data,const float* gy_data,int width,int height,
    const double* state,const float* ux,const float* uy,double* xy,int* ids){
    if(!gx_data||!gy_data||!state||!ux||!uy||!xy||!ids||width<=0||height<=0)return -1;
    try{
        cv::Mat gx(height,width,CV_32F,const_cast<float*>(gx_data)),gy(height,width,CV_32F,const_cast<float*>(gy_data));
        auto edge=ridges(gx,gy,cv::Vec3d(state[0],state[1],state[2]),ux,uy,false);
        for(size_t i=0;i<edge.points.size();++i){xy[2*i]=edge.points[i].x;xy[2*i+1]=edge.points[i].y;ids[i]=edge.ids[i];}
        return int(edge.points.size());
    }catch(...){return -2;}
}

AIM_API int aim_tracking_debug_remap(const float* data,int width,int height,
    const float* mx,const float* my,int rows,int cols,float* output){
    if(!data||!mx||!my||!output||width<=0||height<=0||rows<=0||cols<=0)return -1;
    try{
        cv::Mat image(height,width,CV_32F,const_cast<float*>(data));
        cv::Mat x(rows,cols,CV_32F,const_cast<float*>(mx)),y(rows,cols,CV_32F,const_cast<float*>(my)),out(rows,cols,CV_32F,output);
        cv::remap(image,out,x,y,cv::INTER_LINEAR,cv::BORDER_CONSTANT);return 0;
    }catch(...){return -2;}
}

// Codes: 1 supported, 2 clipped, 3 no Hough proposal, 4 weak geometry,
// 5 ambiguous; negative codes are invalid input / native error, never missing.
static int circle_impl(const unsigned char* data,int width,int height,int stride,
    double sx,double sy,int low,int high,double search,double supportRadius,
    int balanced,int outward,const float* ux,const float* uy,AimResult* output,float minimumStrength,int angleStride=1,int radialStride=1,int iterations=6,int fixedInterpolation=0){
    if(!output)return -1;
    *output={};auto started=std::chrono::steady_clock::now();
    auto finish=[&](int code){output->code=code;output->milliseconds=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();return code;};
    if(!data||!ux||!uy||width<=0||height<=0||stride<width||!std::isfinite(sx)||!std::isfinite(sy)||
       !std::isfinite(search)||search<=0||low<4||high<=low||!std::isfinite(supportRadius)||
       !std::isfinite(minimumStrength)||minimumStrength<=0||
       (angleStride!=1&&angleStride!=2&&angleStride!=4)||(radialStride!=1&&radialStride!=2)||iterations<1||iterations>6||
       (fixedInterpolation!=0&&fixedInterpolation!=1)||
       (supportRadius!=0&&(supportRadius<low||supportRadius>high))||
       (balanced!=0&&balanced!=1)||(outward!=0&&outward!=1)||high>std::numeric_limits<int>::max()/8||
       search>std::numeric_limits<int>::max()/8||std::abs(sx)>std::numeric_limits<int>::max()/4||
       std::abs(sy)>std::numeric_limits<int>::max()/4)return finish(-1);
    try{
        int half=int(std::ceil(high+search+5));
        int x0=std::max(0,int(std::nearbyint(sx))-half),y0=std::max(0,int(std::nearbyint(sy))-half);
        int x1=std::min(width,int(std::nearbyint(sx))+half+1),y1=std::min(height,int(std::nearbyint(sy))+half+1);
        if(x1-x0<12||y1-y0<12)return finish(2);
        cv::Mat frame(height,width,CV_8UC1,const_cast<unsigned char*>(data),stride);
        cv::Mat smooth,gx,gy;
        cv::GaussianBlur(frame(cv::Rect(x0,y0,x1-x0,y1-y0)),smooth,{3,3},.8,0,cv::BORDER_DEFAULT|cv::BORDER_ISOLATED);
        cv::Sobel(smooth,gx,CV_32F,1,0,3);cv::Sobel(smooth,gy,CV_32F,0,1,3);
        std::vector<cv::Vec3f> initial;
        if(supportRadius>0)initial.emplace_back(float(sx-x0),float(sy-y0),float(supportRadius));
        else cv::HoughCircles(smooth,initial,cv::HOUGH_GRADIENT,1,16,100,20,low,high);
        if(initial.empty())return finish(3);
        std::vector<AimCandidate> candidates;
        for(size_t n=0;n<std::min(size_t(8),initial.size());++n){
            const auto& p=initial[n];
            if(std::abs(p[0]+x0-sx)>search||std::abs(p[1]+y0-sy)>search)continue;
            cv::Vec3d start(p[0],p[1],p[2]),state=start;bool valid=true;double cond=0;
            for(int iteration=0;iteration<iterations;++iteration){
                auto edge=ridges(gx,gy,state,ux,uy,outward!=0,minimumStrength,angleStride,radialStride,fixedInterpolation!=0);
                if(edge.points.size()<(Angles/angleStride)*.55){valid=false;break;}
                cv::Matx33d normal=cv::Matx33d::zeros();cv::Vec3d rhs(0,0,0);
                for(auto q:edge.points){
                    cv::Point2d v(state[0]-q.x,state[1]-q.y);double d=cv::norm(v),e=d-state[2];
                    double weight=std::pow(std::max(0.,1-std::pow(e/1.5,2)),2);
                    cv::Vec3d j(v.x/std::max(d,1.),v.y/std::max(d,1.),-1);
                    for(int a=0;a<3;++a){rhs[a]-=j[a]*weight*e;for(int b=0;b<3;++b)normal(a,b)+=j[a]*weight*j[b];}
                }
                cond=condition(normal);cv::Vec3d change;
                if(cond>80||!cv::solve(normal,rhs,change,cv::DECOMP_LU)){valid=false;break;}
                state+=change;
                if(std::hypot(state[0]-start[0],state[1]-start[1])>4||std::abs(state[2]-start[2])>3){valid=false;break;}
                if(cv::norm(change)<.01)break;
            }
            if(!valid||state[2]<low||state[2]>high)continue;
            auto edge=ridges(gx,gy,state,ux,uy,outward!=0,minimumStrength,angleStride,radialStride,fixedInterpolation!=0);
            std::vector<double> residual,angle;std::array<int,8> sectors{};
            cv::Matx33d information=cv::Matx33d::zeros();
            for(size_t i=0;i<edge.points.size();++i){
                auto v=edge.points[i]-cv::Point2d(state[0],state[1]);double d=cv::norm(v),e=std::abs(d-state[2]);
                if(e>1.25)continue;
                residual.push_back(e);++sectors[edge.ids[i]/16];
                double theta=std::atan2(v.y,v.x);if(theta<0)theta+=2*CV_PI;angle.push_back(theta);
                cv::Vec3d row(v.x/std::max(d,1.),v.y/std::max(d,1.),-1.);
                for(int a=0;a<3;++a)for(int b=0;b<3;++b)information(a,b)+=row[a]*row[b];
            }
            double coverage=double(residual.size())/(Angles/angleStride);int count=0;
            for(int value:sectors)count+=value>=8/angleStride;
            if(coverage<.60)continue;
            std::sort(angle.begin(),angle.end());double gap=angle.front()+2*CV_PI-angle.back();
            for(size_t i=1;i<angle.size();++i)gap=std::max(gap,angle[i]-angle[i-1]);
            gap*=180/CV_PI;double finalCondition=condition(information);
            if((!balanced&&count<6)||(balanced&&(gap>90||finalCondition>10)))continue;
            double p95=quantile(residual,.95);
            candidates.push_back({state[0]+x0,state[1]+y0,state[2],coverage,p95,cond,coverage-.08*p95,gap,finalCondition,count});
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

// Preserve ABI4's entry point and defaults. The optional research entry point
// changes only the gradient gate, never coverage, conditioning or ambiguity.
AIM_API int aim_tracking_circle(const unsigned char* data,int width,int height,int stride,
    double sx,double sy,int low,int high,double search,double supportRadius,
    int balanced,int outward,const float* ux,const float* uy,AimResult* output){
    return circle_impl(data,width,height,stride,sx,sy,low,high,search,supportRadius,
        balanced,outward,ux,uy,output,28.f);
}
AIM_API int aim_tracking_circle_strength(const unsigned char* data,int width,int height,int stride,
    double sx,double sy,int low,int high,double search,double supportRadius,
    int balanced,int outward,const float* ux,const float* uy,AimResult* output,float minimumStrength){
    return circle_impl(data,width,height,stride,sx,sy,low,high,search,supportRadius,
        balanced,outward,ux,uy,output,minimumStrength);
}
AIM_API int aim_tracking_circle_profile(const unsigned char* data,int width,int height,int stride,
    double sx,double sy,int low,int high,double search,double supportRadius,
    int balanced,int outward,const float* ux,const float* uy,AimResult* output,float minimumStrength,
    int angleStride,int radialStride,int iterations){
    return circle_impl(data,width,height,stride,sx,sy,low,high,search,supportRadius,
        balanced,outward,ux,uy,output,minimumStrength,angleStride,radialStride,iterations);
}
AIM_API int aim_tracking_circle_profile_v2(const unsigned char* data,int width,int height,int stride,
    double sx,double sy,int low,int high,double search,double supportRadius,
    int balanced,int outward,const float* ux,const float* uy,AimResult* output,float minimumStrength,
    int angleStride,int radialStride,int iterations,int fixedInterpolation){
    return circle_impl(data,width,height,stride,sx,sy,low,high,search,supportRadius,
        balanced,outward,ux,uy,output,minimumStrength,angleStride,radialStride,iterations,fixedInterpolation);
}
