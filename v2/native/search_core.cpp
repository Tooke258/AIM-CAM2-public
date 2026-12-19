// One frame call: unchanged multi-seed search, ellipse fallback and scale gates.
#include "tracking_cpu.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr int N=128;
using Ellipse=cv::Vec<double,5>;
struct Edge {std::vector<cv::Point2d> points;std::vector<int> ids;};
double quantile(std::vector<double> values,double q){
    std::sort(values.begin(),values.end());double k=(values.size()-1)*q;int lo=int(k),hi=std::min(lo+1,int(values.size())-1);
    return values[lo]+(values[hi]-values[lo])*(k-lo);
}
template<class T> float sample(const cv::Mat& image,float x,float y){
    int ix=int(std::floor(x)),iy=int(std::floor(y));float fx=x-ix,fy=y-iy;
    auto p=[&](int xx,int yy){return xx>=0&&xx<image.cols&&yy>=0&&yy<image.rows?float(image.at<T>(yy,xx)):0.f;};
    float a=p(ix,iy),b=p(ix,iy+1);float top=a+fx*(p(ix+1,iy)-a),bottom=b+fx*(p(ix+1,iy+1)-b);
    return top+fy*(bottom-top);
}
double gray_sample(const cv::Mat& image,float x,float y){return cv::saturate_cast<unsigned char>(sample<unsigned char>(image,x,y));}
bool supported(const AimReference& r,double x){
    if(x<r.x_coverage[0]||x>r.x_coverage[1])return false;
    if(r.interval_count<0)return true;
    for(int i=0;i<r.interval_count;++i)if(r.intervals[2*i]<=x&&x<=r.intervals[2*i+1])return true;
    return false;
}
bool local_width(const AimReference& r,double x,double y,double& width){
    if(!r.valid||!supported(r,x))return false;
    double slope=((2*r.top[0]*x+r.top[1])+(2*r.bottom[0]*x+r.bottom[1]))/2;
    double length=std::hypot(slope,1.),nx=-slope/length,ny=1/length;
    double distance[2];const double* curves[2]={r.top,r.bottom};
    for(int i=0;i<2;++i){
        const double* c=curves[i];double a=c[0]*nx*nx,b=2*c[0]*x*nx+c[1]*nx-ny,d=(c[0]*x+c[1])*x+c[2]-y;
        if(a==0){if(b==0)return false;distance[i]=-d/b;}
        else{
            double discriminant=b*b-4*a*d;if(discriminant<0)return false;
            double q=-.5*(b+std::copysign(std::sqrt(discriminant),b));
            double t0=q/a,t1=q!=0?d/q:-b/(2*a);distance[i]=std::abs(t0)<std::abs(t1)?t0:t1;
        }
        if(!std::isfinite(distance[i])||!supported(r,x+distance[i]*nx))return false;
    }
    if(distance[0]*distance[1]>0)return false;
    width=std::abs(distance[1]-distance[0]);return std::isfinite(width)&&width>0;
}
Ellipse from_rect(const cv::RotatedRect& r){return {r.center.x,r.center.y,r.size.width/2.,r.size.height/2.,double(r.angle)*(CV_PI/180)};}
bool plausible(const Ellipse& e,double sx,double sy,int low,int high){
    for(double value:e.val)if(!std::isfinite(value))return false;
    double lo=std::min(e[2],e[3]),hi=std::max(e[2],e[3]);if(lo<=0)return false;
    double radius=std::sqrt(e[2]*e[3]);return low<=radius&&radius<=high&&hi/lo<=1.5&&lo>=low*.8&&hi<=high*1.2&&std::hypot(e[0]-sx,e[1]-sy)<=12;
}
double residual(const cv::Point2d& p,const Ellipse& e){
    double co=std::cos(e[4]),si=std::sin(e[4]),qx=p.x-e[0],qy=p.y-e[1];
    double px=qx*co+qy*si,py=-qx*si+qy*co,t=std::atan2(py/e[3],px/e[2]);
    for(int i=0;i<4;++i){
        double c=std::cos(t),s=std::sin(t),ex=e[2]*c,ey=e[3]*s,dx=-e[2]*s,dy=e[3]*c;
        double numerator=(ex-px)*dx+(ey-py)*dy,denom=dx*dx+dy*dy-(ex-px)*ex-(ey-py)*ey;
        t-=std::abs(denom)>1e-9?std::clamp(numerator/denom,-.3,.3):0;
    }
    return std::hypot(e[2]*std::cos(t)-px,e[3]*std::sin(t)-py);
}
struct Boundary {double x,y,nx,ny;};
std::array<Boundary,N> boundary(const Ellipse& e,const float* ct,const float* st){
    std::array<Boundary,N> result;double co=std::cos(e[4]),si=std::sin(e[4]);
    for(int i=0;i<N;++i){
        double nx=ct[i]/e[2]*co-st[i]/e[3]*si,ny=ct[i]/e[2]*si+st[i]/e[3]*co,length=std::hypot(nx,ny);
        result[i]={e[0]+e[2]*ct[i]*co-e[3]*st[i]*si,e[1]+e[2]*ct[i]*si+e[3]*st[i]*co,nx/length,ny/length};
    }return result;
}
Edge ellipse_ridges(const cv::Mat& gx,const cv::Mat& gy,const Ellipse& e,const float* ct,const float* st){
    auto shape=boundary(e,ct,st);Edge out;out.points.reserve(N);out.ids.reserve(N);
    for(int i=0;i<N;++i){
        const auto& p=shape[i];std::array<double,21> g{},align{};
        for(int j=0;j<21;++j){
            double offset=-2.5f+j*.25f;float xx=float(p.x+p.nx*offset),yy=float(p.y+p.ny*offset);
            float a=sample<float>(gx,xx,yy),b=sample<float>(gy,xx,yy);
            g[j]=a*p.nx+b*p.ny;align[j]=g[j]/std::max(std::hypot(a,b),1.f);
        }
        int best=-1;double cost=1e6;
        for(int j=1;j<20;++j)if(g[j]>=g[j-1]&&g[j]>g[j+1]&&g[j]>=28&&align[j]>=.8){
            double value=std::abs(-2.5f+j*.25f)+double(.001f)/(g[j]+1);if(value<cost){cost=value;best=j;}
        }
        if(best<0)continue;
        double denominator=g[best-1]-2*g[best]+g[best+1];float shift=std::abs(denominator)>1e-6?float(.5*(g[best-1]-g[best+1])/denominator):0.f;
        float offset=(-2.5f+best*.25f)+std::clamp(shift,-.5f,.5f)*.25f;
        out.points.emplace_back(p.x+p.nx*offset,p.y+p.ny*offset);out.ids.push_back(i);
    }return out;
}
Ellipse fit_ellipse(const std::vector<cv::Point2d>& points){
    std::vector<cv::Point2f> converted;converted.reserve(points.size());for(auto p:points)converted.emplace_back(float(p.x),float(p.y));
    return from_rect(cv::fitEllipseAMS(converted));
}
bool refine_ellipse(const cv::Mat& gray,double sx,double sy,double diameter,int low,int high,
                    const float* ct,const float* st,AimFrameResult& result){
    int half=high+19,x0=std::max(0,int(std::nearbyint(sx))-half),y0=std::max(0,int(std::nearbyint(sy))-half);
    int x1=std::min(gray.cols,int(std::nearbyint(sx))+half+1),y1=std::min(gray.rows,int(std::nearbyint(sy))+half+1);
    if(x1-x0<16||y1-y0<16)return false;
    cv::Mat smooth,gx,gy;cv::GaussianBlur(gray(cv::Rect(x0,y0,x1-x0,y1-y0)),smooth,{3,3},.8,0,cv::BORDER_DEFAULT|cv::BORDER_ISOLATED);
    cv::Sobel(smooth,gx,CV_32F,1,0);cv::Sobel(smooth,gy,CV_32F,0,1);
    Ellipse start(sx-x0,sy-y0,diameter/2,diameter/2,0),state=start;
    if(!plausible(start,sx-x0,sy-y0,low,high))return false;
    for(int iteration=0;iteration<4;++iteration){
        auto edge=ellipse_ridges(gx,gy,state,ct,st);if(edge.points.size()<N*.55)return false;
        Ellipse fitted=fit_ellipse(edge.points);std::vector<cv::Point2d> keep;
        for(auto p:edge.points)if(residual(p,fitted)<=1.5)keep.push_back(p);
        if(keep.size()<N*.55)return false;fitted=fit_ellipse(keep);
        if(!plausible(fitted,sx-x0,sy-y0,low,high))return false;
        double lowDelta=std::min(fitted[2],fitted[3])-std::min(start[2],start[3]),highDelta=std::max(fitted[2],fitted[3])-std::max(start[2],start[3]);
        if(std::hypot(fitted[0]-start[0],fitted[1]-start[1])>4||std::max(std::abs(lowDelta),std::abs(highDelta))>3)return false;
        double change=std::hypot(fitted[0]-state[0],fitted[1]-state[1])+std::hypot(std::min(fitted[2],fitted[3])-std::min(state[2],state[3]),std::max(fitted[2],fitted[3])-std::max(state[2],state[3]));
        state=fitted;if(change<.02)break;
    }
    auto edge=ellipse_ridges(gx,gy,state,ct,st);std::vector<double> errors,angles;std::vector<int> inliers;
    auto shape=boundary(state,ct,st);
    for(size_t j=0;j<edge.points.size();++j){double error=residual(edge.points[j],state);if(error>1.25)continue;
        errors.push_back(error);inliers.push_back(edge.ids[j]);double a=std::atan2(edge.points[j].y-state[1],edge.points[j].x-state[0]);angles.push_back(a<0?a+2*CV_PI:a);
    }
    double coverage=double(errors.size())/N;if(coverage<.65)return false;
    std::sort(angles.begin(),angles.end());double gap=angles.front()+2*CV_PI-angles.back();for(size_t i=1;i<angles.size();++i)gap=std::max(gap,angles[i]-angles[i-1]);gap*=180/CV_PI;
    cv::Mat center(int(inliers.size()),2,CV_64F),nuisance(int(inliers.size()),3,CV_64F);double co=std::cos(state[4]),si=std::sin(state[4]);
    for(size_t j=0;j<inliers.size();++j){int i=inliers[j];double nx=shape[i].nx,ny=shape[i].ny;
        center.at<double>(int(j),0)=-nx;center.at<double>(int(j),1)=-ny;
        nuisance.at<double>(int(j),0)=-ct[i]*(nx*co+ny*si);
        nuisance.at<double>(int(j),1)=-st[i]*(-nx*si+ny*co);
        nuisance.at<double>(int(j),2)=-(nx*(-state[2]*ct[i]*si-state[3]*st[i]*co)+ny*(state[2]*ct[i]*co-state[3]*st[i]*si))/std::sqrt(state[2]*state[3]);
    }
    cv::SVD svd(nuisance);cv::Mat projected=center.clone();double largest=svd.w.at<double>(0);
    for(int k=0;k<svd.w.rows;++k)if(svd.w.at<double>(k)>largest*1e-6){cv::Mat u=svd.u.col(k);projected-=u*(u.t()*center);}
    cv::Mat eigen;cv::eigen(projected.t()*projected,eigen);double smallest=eigen.at<double>(1),condition=smallest>1e-8?eigen.at<double>(0)/smallest:std::numeric_limits<double>::infinity();
    double unitScale=smallest>1e-8?1/std::sqrt(smallest):std::numeric_limits<double>::infinity();
    if(gap>120||condition>10||unitScale>.5)return false;
    std::vector<double> contrast;contrast.reserve(N);
    for(auto p:shape)contrast.push_back(gray_sample(smooth,float(p.x+4*p.nx),float(p.y+4*p.ny))-gray_sample(smooth,float(p.x-4*p.nx),float(p.y-4*p.ny)));
    double median=quantile(contrast,.5);if(median<8)return false;
    result={};result.code=1;result.family=2;result.x=state[0]+x0;result.y=state[1]+y0;result.diameter0=2*state[2];result.diameter1=2*state[3];result.angle_deg=state[4]*(180/CV_PI);
    result.radius=std::sqrt(state[2]*state[3]);result.coverage=coverage;result.p95=quantile(errors,.95);result.gap=gap;result.final_condition=condition;result.unit_scale=unitScale;result.contrast=median;
    cv::SVD balance(center.t()*center,cv::SVD::NO_UV);result.normal_condition=balance.w.at<double>(0)/balance.w.at<double>(1);
    result.score=coverage-.08*result.p95+.001*std::min(median,160.);return true;
}
bool scale_ok(const AimFrameResult& fit,const AimReference& ref,const AimScale& scale,double cx,double cy){
    if(fit.x<scale.x_coverage[0]||fit.x>scale.x_coverage[1]||std::hypot(fit.x-cx,fit.y-cy)>12)return false;
    double width;if(!local_width(ref,fit.x,fit.y,width))return false;
    double a=std::min(fit.diameter0,fit.diameter1)/width,b=std::max(fit.diameter0,fit.diameter1)/width;
    return a>=scale.bounds[0]&&a<=scale.bounds[1]&&b>=scale.bounds[2]&&b<=scale.bounds[3];
}
}

AIM_API int aim_tracking_frame_result_size(){return sizeof(AimFrameResult);}
AIM_API int aim_tracking_frame(const unsigned char* data,int width,int height,int stride,double cx,double cy,
    const AimReference* ref,const AimScale* scale,const float* ct,const float* st,AimFrameResult* output){
    if(!output)return -1;*output={};auto start=std::chrono::steady_clock::now();
    auto finish=[&](int code){output->code=code;output->milliseconds=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return code;};
    if(!data||!ref||!scale||!ct||!st||width<=0||height<=0||stride<width||!std::isfinite(cx)||!std::isfinite(cy)||
       std::abs(cx)>std::numeric_limits<int>::max()/4||std::abs(cy)>std::numeric_limits<int>::max()/4||
       ref->interval_count< -1||ref->interval_count>std::numeric_limits<int>::max()/2||
       (ref->interval_count>0&&!ref->intervals)||
       (ref->valid!=0&&ref->valid!=1)||(scale->adaptive_radius!=0&&scale->adaptive_radius!=1)||
       (scale->seed_lattice!=0&&scale->seed_lattice!=1)||(scale->outward!=0&&scale->outward!=1))return finish(-1);
    try{
        for(double v:ref->top)if(!std::isfinite(v))return finish(-1);
        for(double v:ref->bottom)if(!std::isfinite(v))return finish(-1);
        for(double v:ref->x_coverage)if(!std::isfinite(v))return finish(-1);
        for(double v:scale->median)if(!std::isfinite(v)||v<=0)return finish(-1);
        for(double v:scale->bounds)if(!std::isfinite(v))return finish(-1);
        for(double v:scale->x_coverage)if(!std::isfinite(v))return finish(-1);
        if(ref->x_coverage[0]>ref->x_coverage[1]||scale->x_coverage[0]>scale->x_coverage[1]||
           scale->bounds[0]>scale->bounds[1]||scale->bounds[2]>scale->bounds[3])return finish(-1);
        for(int i=0;i<ref->interval_count;++i)if(!std::isfinite(ref->intervals[2*i])||!std::isfinite(ref->intervals[2*i+1])||ref->intervals[2*i]>ref->intervals[2*i+1])return finish(-1);
        double w;if(!local_width(*ref,cx,cy,w))return finish(2);
        double anchorX=scale->seed_lattice?std::floor(cx/4+.5)*4:cx,anchorY=scale->seed_lattice?std::floor(cy/4+.5)*4:cy;
        if(scale->seed_lattice&&!local_width(*ref,anchorX,anchorY,w))return finish(2);
        double diameter=w*std::sqrt(scale->median[0]*scale->median[1]);int low=32,high=62;
        if(scale->adaptive_radius){
            double lower=std::floor(w*std::min(scale->bounds[0],scale->bounds[2])/2),upper=std::ceil(w*std::max(scale->bounds[1],scale->bounds[3])/2);
            double limit=std::numeric_limits<int>::max()/8.;
            if(!std::isfinite(lower)||!std::isfinite(upper)||std::abs(lower)>limit||std::abs(upper)>limit)return finish(-1);
            low=std::max(4,int(lower)-3);high=std::max(low+1,int(upper)+3);
        }
        if(!std::isfinite(diameter)||diameter/2<low||diameter/2>high)return finish(3);
        std::vector<cv::Point> offsets;for(int x:{-8,-4,0,4,8})for(int y:{-8,-4,0,4,8})offsets.emplace_back(x,y);
        std::stable_sort(offsets.begin(),offsets.end(),[](auto a,auto b){return a.dot(a)<b.dot(b);});
        cv::Mat gray(height,width,CV_8UC1,const_cast<unsigned char*>(data),stride);std::vector<AimFrameResult> proposals;
        for(int family=1;family<=2;++family){
            for(auto offset:offsets){
                double sx=anchorX+offset.x,sy=anchorY+offset.y;AimFrameResult fit{};bool accepted=false;
                if(family==1){
                    ++output->circle_attempts;AimResult circle{};
                    int code=aim_tracking_circle(data,width,height,stride,sx,sy,low,high,12,diameter/2,1,scale->outward,ct,st,&circle);
                    if(code<0)return finish(code);
                    if(code==1){
                        const auto& c=circle.candidates[0];std::vector<double> contrast;int strong=0;
                        for(int i=0;i<N;++i){
                            float xi=float(c.x)+float(c.r-4)*ct[i],yi=float(c.y)+float(c.r-4)*st[i];
                            float xo=float(c.x)+float(c.r+4)*ct[i],yo=float(c.y)+float(c.r+4)*st[i];
                            double delta=gray_sample(gray,xo,yo)-gray_sample(gray,xi,yi);contrast.push_back(delta);strong+=delta>=8;
                        }
                        if(quantile(contrast,.5)>=8&&double(strong)/N>=.6){
                            fit.family=1;fit.x=c.x;fit.y=c.y;fit.diameter0=fit.diameter1=2*c.r;fit.radius=c.r;fit.coverage=c.coverage;fit.p95=c.p95;fit.condition=c.condition;fit.score=c.score;fit.gap=c.gap;fit.final_condition=c.final_condition;accepted=true;
                        }
                    }
                }else{
                    ++output->ellipse_attempts;
                    try{accepted=refine_ellipse(gray,sx,sy,diameter,low,high,ct,st,fit);}
                    catch(const cv::Exception&){accepted=false;}
                }
                if(accepted&&scale_ok(fit,*ref,*scale,cx,cy))proposals.push_back(fit);
            }
            if(!proposals.empty())break;
        }
        if(proposals.empty())return finish(4);
        std::stable_sort(proposals.begin(),proposals.end(),[](const auto& a,const auto& b){return a.score>b.score;});
        double spread=0;for(const auto& p:proposals)if(p.score>=proposals[0].score-.04)spread=std::max(spread,std::hypot(p.x-proposals[0].x,p.y-proposals[0].y));
        int circles=output->circle_attempts,ellipses=output->ellipse_attempts;*output=proposals[0];output->circle_attempts=circles;output->ellipse_attempts=ellipses;output->spread=spread;
        return finish(spread>2?5:1);
    }catch(...){return finish(-2);}
}
