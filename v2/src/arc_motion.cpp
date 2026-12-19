#include "arc_motion.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

static constexpr double pi=3.141592653589793;
ArcMotion::ArcMotion(cv::Point2d c,double r,bool adaptiveRadius):x_(cv::Mat::zeros(8,1,CV_64F)),p_(cv::Mat::zeros(8,8,CV_64F)),adaptiveRadius_(adaptiveRadius){
    x_.at<double>(0)=c.x;x_.at<double>(1)=c.y;x_.at<double>(6)=r;
    double variance[8]={.25,.25,1e5,1e5,1e6,1e6,4,adaptiveRadius?400.:.1};for(int i=0;i<8;++i)p_.at<double>(i,i)=variance[i];
}
void ArcMotion::predict(double dt){
    cv::Mat f=cv::Mat::eye(8,8,CV_64F);
    for(int a=0;a<2;++a){f.at<double>(a,a+2)=dt;f.at<double>(a,a+4)=dt*dt/2;f.at<double>(a+2,a+4)=dt;}
    f.at<double>(6,7)=dt;
    cv::Mat q=cv::Mat::zeros(8,8,CV_64F);
    double factors[3][3]={{std::pow(dt,5)/20,std::pow(dt,4)/8,std::pow(dt,3)/6},{std::pow(dt,4)/8,std::pow(dt,3)/3,dt*dt/2},{std::pow(dt,3)/6,dt*dt/2,dt}};
    for(int axis=0;axis<2;++axis)for(int i=0;i<3;++i)for(int j=0;j<3;++j)q.at<double>(axis+2*i,axis+2*j)=factors[i][j]*2e6;
    // The optional scale model allows changing radius velocity throughout a depth trajectory.
    // Weak-arc uncertainty is handled by the geometry checks, not a false constant-radius prior.
    double radiusAccelerationNoise=adaptiveRadius_?100.:.001;
    q.at<double>(6,6)=radiusAccelerationNoise*dt*dt*dt/3;q.at<double>(6,7)=q.at<double>(7,6)=radiusAccelerationNoise*dt*dt/2;q.at<double>(7,7)=radiusAccelerationNoise*dt;
    x_=f*x_;p_=f*p_*f.t()+q;
}
double ArcMotion::majorSigma()const{
    cv::Mat eigen;cv::eigen(p_(cv::Rect(0,0,2,2)),eigen);return std::sqrt(std::max(0.,eigen.at<double>(0)));
}
double ArcMotion::radiusSigma()const{return std::sqrt(std::max(0.,p_.at<double>(6,6)));}
ArcUpdate ArcMotion::update(const std::vector<ArcEdge>& points){
    ArcUpdate out;out.majorSigma=majorSigma();if(points.size()<9)return out;
    cv::Mat prior=x_.clone(),info=p_.inv(cv::DECOMP_SVD),candidate=x_.clone(),h;
    // Correlated nearby edge samples are downweighted; this noise floor is a configurable prototype assumption.
    constexpr double variance=.35*.35*3;
    auto assemble=[&](const cv::Mat& state,cv::Mat& hessian,cv::Mat& gradient){
        hessian=info.clone();gradient=info*(state-prior);
        double cx=state.at<double>(0),cy=state.at<double>(1),r=state.at<double>(6);
        for(const auto& edge:points){double dx=cx-edge.x,dy=cy-edge.y,len=std::hypot(dx,dy);if(len<1e-6)continue;
            double e=len-r,weight=std::min(1.,.75/std::max(1e-6,std::abs(e)))/variance;
            cv::Mat j=cv::Mat::zeros(8,1,CV_64F);j.at<double>(0)=dx/len;j.at<double>(1)=dy/len;j.at<double>(6)=-1;
            hessian+=weight*j*j.t();gradient+=weight*j*e;
        }
    };
    for(int iteration=0;iteration<8;++iteration){
        cv::Mat gradient,step;assemble(candidate,h,gradient);
        if(!cv::solve(h,-gradient,step,cv::DECOMP_SVD))return out;
        candidate+=step;if(cv::norm(step)<1e-5)break;
    }
    double cx=candidate.at<double>(0),cy=candidate.at<double>(1),r=candidate.at<double>(6);
    cv::Mat data=cv::Mat::zeros(3,3,CV_64F);std::vector<double> angles;double ss=0;
    for(const auto& edge:points){double dx=cx-edge.x,dy=cy-edge.y,len=std::hypot(dx,dy),residual=len-r;
        if(std::abs(residual)>1.2)continue;
        ++out.inliers;ss+=residual*residual;angles.push_back(std::atan2(edge.y-cy,edge.x-cx));
        cv::Mat j=(cv::Mat_<double>(3,1)<<dx/len,dy/len,-1);data+=j*j.t()/variance;
    }
    if(out.inliers<9)return out;
    std::sort(angles.begin(),angles.end());double gap=0;
    for(size_t i=1;i<angles.size();++i)gap=std::max(gap,angles[i]-angles[i-1]);gap=std::max(gap,angles.front()+2*pi-angles.back());
    out.spanDegrees=(2*pi-gap)*180/pi;out.rms=std::sqrt(ss/out.inliers);
    cv::Mat eig;cv::eigen(data,eig);double largest=eig.at<double>(0),smallest=eig.at<double>(2);
    out.dataCondition=largest/std::max(smallest,1e-12);out.priorDominated=out.dataCondition>1000;
    // With changing depth, a radius prior cannot substitute for curvature information.
    // This conservative, dimensionless gate applies only to the opt-in scale model.
    if(adaptiveRadius_&&out.dataCondition>300)return out;
    cv::Mat gradient;assemble(candidate,h,gradient);cv::Mat covariance=h.inv(cv::DECOMP_SVD);
    cv::eigen(covariance(cv::Rect(0,0,2,2)),eig);out.majorSigma=std::sqrt(std::max(0.,eig.at<double>(0)));
    bool geometric=out.rms<.65&&out.inliers>=int(points.size()*.7)&&r>4&&r>radius()*.7&&r<radius()*1.3;
    double displacementGate=std::max({8.,radius()*.5,std::min(80.,4*majorSigma())});
    bool bounded=cv::norm(cv::Point2d(cx,cy)-center())<displacementGate&&out.majorSigma<2.;
    if(!geometric||!bounded)return out;
    x_=candidate;p_=(covariance+covariance.t())*.5;
    // A position floor prevents a long stream of nearly identical samples claiming unlimited precision.
    p_.at<double>(0,0)+=.0025;p_.at<double>(1,1)+=.0025;
    out.majorSigma=majorSigma();
    out.accepted=true;return out;
}
