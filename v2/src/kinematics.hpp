#pragma once
#include <opencv2/core.hpp>
#include <limits>
#include <string>

struct KinematicsCamera {
    cv::Size imageSize;
    cv::Mat processingMatrix;
    bool distortionCorrected=false;
    bool syntheticCalibration=false;
};

struct KinematicsResult {
    static double missing(){return std::numeric_limits<double>::quiet_NaN();}
    bool available=false,modelStateValid=false,predictionValid=false,directionValid=false;
    bool parametersCalibrated=false;
    cv::Point2d position{missing(),missing()},velocity{missing(),missing()},acceleration{missing(),missing()},next{missing(),missing()};
    double speed=missing(),headingDegrees=missing(),accelerationMagnitude=missing(),tangentialAcceleration=missing();
    double trackingPositionSigma=missing(),expectedRadiusApprox=missing(),radiusRatio=missing();
};

// Stateless geometric conversion; temporal estimation remains in ArcMotion.
class PlanarKinematics {
public:
    PlanarKinematics(const std::string& profile,const KinematicsCamera& camera);
    KinematicsResult evaluate(cv::Point2d pixel,cv::Point2d pixelVelocity,cv::Point2d pixelAcceleration,
        cv::Point2d nextPixel,double observedRadius,const cv::Matx22d& pixelCovariance,
        bool stateValid,bool nextValid) const;
    std::string metadataJson() const;
    bool placeholder() const {return status_=="placeholder";}
    bool parametersCalibrated() const {return calibrated_;}
private:
    bool map(cv::Point2d pixel,cv::Point2d& position,double& cameraDepth) const;
    std::string id_,status_,intrinsicsSource_,coordinateDomain_;
    cv::Size size_;
    cv::Matx33d k_,inverseK_,imageToPlane_;
    cv::Vec3d origin_,axisX_,axisY_,normal_;
    double ballDiameter_=0,minDirectionSpeed_=0,minIncidenceCosine_=0;
    bool calibrated_=false;
};
