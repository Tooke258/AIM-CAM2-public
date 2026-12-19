#include "kinematics.hpp"
#include <cmath>
#include <stdexcept>

namespace {
double number(const cv::FileNode& node,const char* name){
    if(node[name].empty()||(!node[name].isReal()&&!node[name].isInt()))throw std::runtime_error(std::string("Kinematics: missing numeric ")+name);
    double v=double(node[name]);if(!std::isfinite(v))throw std::runtime_error(std::string("Kinematics: nonfinite ")+name);return v;
}
cv::Vec3d vector3(const cv::FileNode& node,const char* name){
    auto n=node[name];if(!n.isSeq()||n.size()!=3)throw std::runtime_error(std::string("Kinematics: require 3-vector ")+name);
    cv::Vec3d v;for(int i=0;i<3;++i){if(!n[i].isReal()&&!n[i].isInt())throw std::runtime_error("Kinematics: plane vectors must be numeric");v[i]=double(n[i]);if(!std::isfinite(v[i]))throw std::runtime_error("Kinematics: nonfinite plane vector");}return v;
}
bool finite(cv::Point2d p){return std::isfinite(p.x)&&std::isfinite(p.y);}
}

PlanarKinematics::PlanarKinematics(const std::string& path,const KinematicsCamera& camera):size_(camera.imageSize){
    cv::FileStorage f(path,cv::FileStorage::READ);if(!f.isOpened())throw std::runtime_error("Cannot open kinematics profile: "+path);
    if(number(f.root(),"format_version")!=1)throw std::runtime_error("Kinematics: unsupported profile version");
    f["profile_id"]>>id_;f["parameters_status"]>>status_;f["intrinsics_source"]>>intrinsicsSource_;
    if(id_.empty()||(status_!="placeholder"&&status_!="calibrated"))throw std::runtime_error("Kinematics: require profile_id and explicit placeholder/calibrated status");
    if(number(f.root(),"image_width")!=size_.width||number(f.root(),"image_height")!=size_.height)throw std::runtime_error("Kinematics profile resolution differs from input; explicit profile adjustment required");
    if(intrinsicsSource_=="auto")intrinsicsSource_=camera.distortionCorrected?"processing_calibration":"assumed_lens";
    if(intrinsicsSource_=="processing_calibration"){
        if(!camera.distortionCorrected||camera.processingMatrix.empty())throw std::runtime_error("Kinematics: processing_calibration requires --calibration");
        cv::Mat m;camera.processingMatrix.convertTo(m,CV_64F);
        if(m.rows!=3||m.cols!=3||!cv::checkRange(m))throw std::runtime_error("Kinematics: invalid processing intrinsics");
        for(int y=0;y<3;++y)for(int x=0;x<3;++x)k_(y,x)=m.at<double>(y,x);
    }else if(intrinsicsSource_=="assumed_lens"){
        if(camera.distortionCorrected)throw std::runtime_error("Kinematics: assumed raw-image lens intrinsics cannot be applied to rectified coordinates");
        auto lens=f["assumed_lens"];double focal=number(lens,"focal_length_mm"),sw=number(lens,"sensor_width_mm"),sh=number(lens,"sensor_height_mm");
        if(focal<=0||sw<=0||sh<=0)throw std::runtime_error("Kinematics: focal length and sensor dimensions must be positive");
        k_=cv::Matx33d(focal*size_.width/sw,0,number(lens,"principal_x_px"),0,focal*size_.height/sh,number(lens,"principal_y_px"),0,0,1);
    }else throw std::runtime_error("Kinematics: intrinsics_source must be auto, assumed_lens or processing_calibration");
    if(k_(0,0)<=0||k_(1,1)<=0||std::abs(k_(2,0))+std::abs(k_(2,1))+std::abs(k_(2,2)-1)>1e-9)throw std::runtime_error("Kinematics: invalid camera matrix convention");
    if(status_=="calibrated"&&(!camera.distortionCorrected||camera.syntheticCalibration||intrinsicsSource_!="processing_calibration"))throw std::runtime_error("Kinematics: calibrated status requires a nonsynthetic camera calibration and declared calibrated plane");
    calibrated_=status_=="calibrated";coordinateDomain_=camera.distortionCorrected?"rectified_pixels":"raw_pixels_assuming_no_distortion";
    auto plane=f["motion_plane"];
    origin_=vector3(plane,"origin_camera_m");axisX_=vector3(plane,"axis_x_camera");axisY_=vector3(plane,"axis_y_camera");
    if(origin_[2]<=0||std::abs(cv::norm(axisX_)-1)>1e-6||std::abs(cv::norm(axisY_)-1)>1e-6||std::abs(axisX_.dot(axisY_))>1e-6)throw std::runtime_error("Kinematics: require a forward plane origin and orthonormal metric axes");
    normal_=axisX_.cross(axisY_);
    cv::Matx33d basis(axisX_[0],axisY_[0],origin_[0],axisX_[1],axisY_[1],origin_[1],axisX_[2],axisY_[2],origin_[2]);
    auto forward=k_*basis;if(std::abs(cv::determinant(forward))<1e-9)throw std::runtime_error("Kinematics: degenerate camera/plane geometry");
    inverseK_=k_.inv();imageToPlane_=forward.inv();
    ballDiameter_=number(f.root(),"ball_diameter_m");minDirectionSpeed_=number(f.root(),"min_direction_speed_m_s");minIncidenceCosine_=number(f.root(),"min_incidence_cosine");
    if(ballDiameter_<=0||minDirectionSpeed_<0||minIncidenceCosine_<=0||minIncidenceCosine_>=1)throw std::runtime_error("Kinematics: invalid diameter or validity thresholds");
}

bool PlanarKinematics::map(cv::Point2d p,cv::Point2d& q,double& depth)const{
    if(!finite(p))return false;
    cv::Vec3d ray=inverseK_*cv::Vec3d(p.x,p.y,1);
    if(std::abs(normal_.dot(ray))/cv::norm(ray)<minIncidenceCosine_)return false;
    cv::Vec3d h=imageToPlane_*cv::Vec3d(p.x,p.y,1);if(std::abs(h[2])<1e-12)return false;
    q={h[0]/h[2],h[1]/h[2]};auto cameraPoint=origin_+axisX_*q.x+axisY_*q.y;depth=cameraPoint[2];
    return finite(q)&&std::isfinite(depth)&&depth>0;
}

KinematicsResult PlanarKinematics::evaluate(cv::Point2d p,cv::Point2d v,cv::Point2d a,cv::Point2d nextPixel,
    double observedRadius,const cv::Matx22d& covariance,bool stateValid,bool nextValid)const{
    KinematicsResult out;out.parametersCalibrated=calibrated_;double depth=0;
    if(!finite(v)||!finite(a)||!map(p,out.position,depth))return out;
    auto& h=imageToPlane_;double denominator=h(2,0)*p.x+h(2,1)*p.y+h(2,2);
    double denominatorVelocity=h(2,0)*v.x+h(2,1)*v.y,denominatorAcceleration=h(2,0)*a.x+h(2,1)*a.y;
    double position[2]={out.position.x,out.position.y},velocity[2],acceleration[2];cv::Matx22d jacobian;
    for(int axis=0;axis<2;++axis){
        double numeratorVelocity=h(axis,0)*v.x+h(axis,1)*v.y;
        velocity[axis]=(numeratorVelocity-position[axis]*denominatorVelocity)/denominator;
        double numeratorAcceleration=h(axis,0)*a.x+h(axis,1)*a.y;
        // Exact quotient derivatives include the perspective term, unlike scaling pixel acceleration by a constant.
        acceleration[axis]=(numeratorAcceleration-position[axis]*denominatorAcceleration-2*velocity[axis]*denominatorVelocity)/denominator;
        jacobian(axis,0)=(h(axis,0)-position[axis]*h(2,0))/denominator;
        jacobian(axis,1)=(h(axis,1)-position[axis]*h(2,1))/denominator;
    }
    out.velocity={velocity[0],velocity[1]};out.acceleration={acceleration[0],acceleration[1]};
    if(!finite(out.velocity)||!finite(out.acceleration))return out;
    out.available=true;out.modelStateValid=stateValid;out.speed=cv::norm(out.velocity);out.accelerationMagnitude=cv::norm(out.acceleration);
    out.directionValid=stateValid&&out.speed>minDirectionSpeed_;
    if(out.directionValid)out.headingDegrees=std::atan2(out.velocity.y,out.velocity.x)*180/CV_PI;
    if(stateValid&&out.speed>minDirectionSpeed_)out.tangentialAcceleration=out.velocity.dot(out.acceleration)/out.speed;
    double nextDepth=0;bool nextMapped=map(nextPixel,out.next,nextDepth);out.predictionValid=stateValid&&nextValid&&nextMapped;
    auto worldCovariance=jacobian*covariance*jacobian.t();
    double major=.5*(worldCovariance(0,0)+worldCovariance(1,1)+std::hypot(worldCovariance(0,0)-worldCovariance(1,1),2*worldCovariance(0,1)));
    if(std::isfinite(major)&&major>=0)out.trackingPositionSigma=std::sqrt(major);
    // Small-target sphere approximation, diagnostic only. It does not rescale the motion estimate.
    out.expectedRadiusApprox=std::sqrt(k_(0,0)*k_(1,1))*(ballDiameter_*.5)/depth;
    if(std::isfinite(observedRadius)&&observedRadius>0)out.radiusRatio=observedRadius/out.expectedRadiusApprox;
    return out;
}

std::string PlanarKinematics::metadataJson()const{
    cv::FileStorage f("",cv::FileStorage::WRITE|cv::FileStorage::MEMORY|cv::FileStorage::FORMAT_JSON);
    f<<"format_version"<<1<<"profile_id"<<id_<<"parameters_status"<<status_<<"physical_parameters_calibrated"<<int(calibrated_)
     <<"intrinsics_source"<<intrinsicsSource_<<"input_coordinate_domain"<<coordinateDomain_<<"output_frame"<<"motion_plane_xy"
     <<"motion_dimensions"<<2<<"position_unit"<<"m"<<"velocity_unit"<<"m/s"<<"acceleration_unit"<<"m/s^2"
     <<"image_width"<<size_.width<<"image_height"<<size_.height<<"processing_camera_matrix"<<cv::Mat(k_)
     <<"image_to_plane_homography"<<cv::Mat(imageToPlane_)<<"plane_origin_camera_m"<<cv::Mat(origin_)
     <<"plane_x_axis_camera"<<cv::Mat(axisX_)<<"plane_y_axis_camera"<<cv::Mat(axisY_)
     <<"ball_diameter_m"<<ballDiameter_<<"min_direction_speed_m_s"<<minDirectionSpeed_
     <<"uncertainty_scope"<<"tracking_position_only; excludes lens, plane, depth and timestamp parameter errors"
     <<"radius_diagnostic"<<"approximate; never used to infer depth or rescale position";
    return f.releaseAndGetString();
}
