#pragma once
#include "arc_types.hpp"
#include <opencv2/core.hpp>
#include <vector>
struct ArcUpdate {
    bool accepted=false,priorDominated=false;
    int inliers=0;
    double spanDegrees=0,rms=0,dataCondition=0,majorSigma=0;
};
class ArcMotion {
public:
    ArcMotion(cv::Point2d center,double radius,bool adaptiveRadius=false);
    void predict(double dt);
    ArcUpdate update(const std::vector<ArcEdge>& edges);
    cv::Point2d center()const{return {x_.at<double>(0),x_.at<double>(1)};}
    cv::Point2d velocity()const{return {x_.at<double>(2),x_.at<double>(3)};}
    cv::Point2d acceleration()const{return {x_.at<double>(4),x_.at<double>(5)};}
    double radius()const{return x_.at<double>(6);}
    double radiusRate()const{return x_.at<double>(7);}
    double radiusSigma()const;
    cv::Point2d forecast(double h)const{return center()+velocity()*h+acceleration()*(.5*h*h);}
    double majorSigma()const;
    cv::Matx22d positionCovariance()const{return {p_.at<double>(0,0),p_.at<double>(0,1),p_.at<double>(1,0),p_.at<double>(1,1)};}
private:
    cv::Mat x_,p_;
    bool adaptiveRadius_=false;
};
