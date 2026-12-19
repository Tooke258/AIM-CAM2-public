#pragma once
#include "arc_types.hpp"
#include "kinematics.hpp"
#include <opencv2/core.hpp>
#include <string>
#include <vector>

struct SphereProjection {
    cv::Point2d centerProjection,ellipseCenter;
    cv::RotatedRect ellipse;
    double areaRadius=0,majorRadius=0;
};
struct SphereUpdate {
    bool accepted=false;
    int inliers=0;
    double rms=0,spanDegrees=0,condition=0;
};
class SphereGeometry {
public:
    SphereGeometry(const std::string& file,const KinematicsCamera& context);
    cv::Vec3d cameraCenter(cv::Point2d xy) const;
    cv::Point2d planeCoordinates(cv::Vec3d cameraCenter) const;
    cv::Point2d planeComponents(cv::Vec3d cameraVector) const;
    double normalOffset(cv::Vec3d cameraCenter) const;
    SphereProjection project(cv::Point2d xy) const;
    SphereProjection projectCamera(cv::Vec3d center) const;
    cv::Point2d initialize(cv::Point2d imageCenter,double areaRadius) const;
    cv::Vec3d initializeCamera(cv::Point2d imageCenter,double areaRadius) const;
    double edgeResidual(cv::Point2d pixel,cv::Point2d xy,cv::Vec2d* jacobian=nullptr) const;
    double edgeResidualCamera(cv::Point2d pixel,cv::Vec3d center,cv::Vec3d* jacobian=nullptr) const;
    std::string metadataJson() const;
    bool placeholder()const{return !calibrated_;}
    bool synthetic()const{return synthetic_;}
    bool cameraXYZ()const{return cameraXYZ_;}
    cv::Matx33d cameraMatrix()const{return k_;}
    double ballRadius()const{return radius_;}
    double jerkPsd=2,edgeSigma=.6,minimumArc=200;
private:
    cv::Matx33d k_,inverseK_;
    cv::Vec3d origin_,axisX_,axisY_;
    double radius_=.02;
    bool calibrated_=false,synthetic_=true,corrected_=false,cameraXYZ_=false;
    std::string id_,intrinsicsSource_;
};

// Joint MAP on 6 plane states or 9 camera states, directly using silhouette tangent rays.
class SphereMotion {
public:
    SphereMotion(const SphereGeometry& geometry,cv::Point2d imageCenter,double areaRadius);
    bool predict(double dt);
    SphereUpdate update(const std::vector<ArcEdge>& points);
    cv::Point2d position()const;
    cv::Point2d velocity()const;
    cv::Point2d acceleration()const;
    cv::Vec3d cameraPosition()const;
    cv::Vec3d cameraVelocity()const;
    cv::Vec3d cameraAcceleration()const;
    cv::Vec3d cameraForecast(double h)const;
    SphereProjection projection()const{return geometry_.projectCamera(cameraPosition());}
    SphereProjection forecastProjection(double h)const{return geometry_.projectCamera(cameraForecast(h));}
    cv::Point2d forecast(double h)const{return position()+velocity()*h+acceleration()*(.5*h*h);}
    double positionSigma()const;
    double velocitySigma()const;
    double accelerationSigma()const;
    cv::Mat cameraPositionCovariance()const;
private:
    double majorSigma(int offset)const;
    cv::Vec3d stateCamera(const cv::Mat& state,int offset)const;
    const SphereGeometry& geometry_;
    int dimensions_;
    cv::Mat x_,p_;
};
