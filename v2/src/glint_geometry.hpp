#pragma once
#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>
#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace glint {
using Pair=std::array<cv::Point2d,2>;
struct Rig {double radius=.01;cv::Matx33d k;std::array<cv::Vec3d,2> lights;Pair seed;std::vector<double> distortion;int width=800,height=600;};
inline Pair rectify(Pair raw,const Rig& rig){
    if(rig.distortion.empty())return raw;
    std::vector<cv::Point2d> input(raw.begin(),raw.end()),output;
    cv::undistortPoints(input,output,rig.k,rig.distortion,cv::noArray(),rig.k);
    return {output[0],output[1]};
}
inline cv::Vec3d reflectedPoint(cv::Vec3d c,double radius,cv::Vec3d light){
    cv::Vec3d a=-c,b=light-c;double da=cv::norm(a),db=cv::norm(b);
    if(radius<=0||std::min(da,db)<=radius)throw std::runtime_error("Camera/light inside sphere");
    auto u=a/da,w=b/db;double cosine=std::clamp(u.dot(w),-1.,1.),phi=std::acos(cosine);
    if(phi<1e-12)return c+radius*u;
    auto tangent=w-cosine*u;double length=cv::norm(tangent);if(length<1e-12)throw std::runtime_error("No visible illuminated point");
    auto v=tangent/length;double lo=std::max(0.,phi-std::acos(radius/db)),hi=std::min(phi,std::acos(radius/da));
    if(hi<=lo)throw std::runtime_error("No jointly visible surface");double theta=(lo+hi)/2;
    for(int iteration=0;iteration<30;++iteration){
        auto n=std::cos(theta)*u+std::sin(theta)*v,t=-std::sin(theta)*u+std::cos(theta)*v,p=c+radius*n;
        double gradient=0,curvature=0;
        for(auto q:{cv::Vec3d(0,0,0),light}){auto d=p-q;double distance=cv::norm(d),dt=d.dot(t);
            gradient+=radius*dt/distance;curvature+=(radius*radius-radius*d.dot(n))/distance-radius*radius*dt*dt/(distance*distance*distance);}
        if(std::abs(gradient)<1e-15)break;
        if(gradient>0)hi=theta;else lo=theta;
        double next=curvature>0?theta-gradient/curvature:(lo+hi)/2;theta=next>lo&&next<hi?next:(lo+hi)/2;
    }
    return c+radius*(std::cos(theta)*u+std::sin(theta)*v);
}
inline cv::Vec4d forward(cv::Vec3d center,const Rig& rig){
    cv::Vec4d result;
    for(int i=0;i<2;++i){auto p=rig.k*reflectedPoint(center,rig.radius,rig.lights[i]);if(p[2]<=0)throw std::runtime_error("Glint behind camera");result[2*i]=p[0]/p[2];result[2*i+1]=p[1]/p[2];}
    return result;
}
inline cv::Matx<double,4,3> jacobian(cv::Vec3d center,const Rig& rig){
    cv::Matx<double,4,3> result;double step=std::max(1e-7,cv::norm(center)*1e-5);
    for(int axis=0;axis<3;++axis){cv::Vec3d d(0,0,0);d[axis]=step;auto column=(forward(center+d,rig)-forward(center-d,rig))/(2*step);for(int j=0;j<4;++j)result(j,axis)=column[j];}
    return result;
}
struct Fit {cv::Vec3d center{0,0,0};double rms=0,depthSigma=0,condition=0;bool accepted=false;};
inline Fit solve(Pair points,const Rig& rig,const cv::Vec3d* prior=nullptr,double sigma=.1){
    Fit out;cv::Vec4d observed(points[0].x,points[0].y,points[1].x,points[1].y);cv::Vec3d c;
    if(prior)c=*prior;
    else{double gap=cv::norm(points[0]-points[1]),baseline=cv::norm(rig.lights[0]-rig.lights[1]);
        if(gap<.3||baseline<1e-6)return out;double z=(rig.radius+std::sqrt(rig.radius*rig.radius+2*std::sqrt(rig.k(0,0)*rig.k(1,1))*rig.radius*baseline/gap))/2;
        auto mid=(points[0]+points[1])*.5;auto ray=rig.k.inv()*cv::Vec3d(mid.x,mid.y,1);c=ray*(z/ray[2]);}
    double damping=1e-5;
    for(int iteration=0;iteration<30;++iteration){
        if(c[2]<=rig.radius)return out;auto residual=forward(c,rig)-observed;auto j=jacobian(c,rig);auto h=j.t()*j;auto g=j.t()*residual;
        double cost=residual.dot(residual);if(cv::norm(g)<1e-9)break;bool improved=false;cv::Vec3d step;
        for(int attempt=0;attempt<10;++attempt){auto regular=h;for(int i=0;i<3;++i)regular(i,i)+=damping*std::max(1.,h(i,i));
            if(!cv::solve(regular,-g,step,cv::DECOMP_CHOLESKY))return out;auto candidate=c+step;bool valid=false;
            try{auto r=forward(candidate,rig)-observed;valid=candidate[2]>rig.radius&&r.dot(r)<cost;}catch(const std::exception&){}
            if(valid){c=candidate;damping=std::max(1e-12,damping/3);improved=true;break;}damping*=10;
        }
        if(!improved||cv::norm(step)<1e-10)break;
    }
    auto r=forward(c,rig)-observed;auto j=jacobian(c,rig);auto h=j.t()*j;cv::Vec3d eigen;cv::eigen(h,eigen);
    out.center=c;out.rms=std::sqrt(r.dot(r)/4);out.condition=eigen[0]/std::max(1e-30,eigen[2]);
    out.accepted=eigen[2]>1e-9&&out.condition<1e8&&out.rms<=.8&&c[2]>rig.radius;
    out.depthSigma=sigma*std::sqrt(std::max(0.,h.inv(cv::DECOMP_SVD)(2,2)));return out;
}
}
