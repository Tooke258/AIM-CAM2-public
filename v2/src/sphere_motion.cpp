#include "sphere_motion.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
double number(const cv::FileNode& n,const char* name){auto v=n[name];
    if(v.empty()||(!v.isReal()&&!v.isInt())||!std::isfinite(double(v)))throw std::runtime_error(std::string("Sphere: require finite ")+name);
    return double(v);
}
cv::Vec3d vector3(const cv::FileNode& n,const char* name){auto v=n[name];if(!v.isSeq()||v.size()!=3)throw std::runtime_error("Sphere: require 3-vector");
    cv::Vec3d r;for(int i=0;i<3;++i){if(!v[i].isReal()&&!v[i].isInt())throw std::runtime_error("Sphere: plane vector must be numeric");r[i]=double(v[i]);if(!std::isfinite(r[i]))throw std::runtime_error("Sphere: nonfinite plane");}return r;
}
}
SphereGeometry::SphereGeometry(const std::string& path,const KinematicsCamera& context){
    cv::FileStorage f(path,cv::FileStorage::READ);if(!f.isOpened())throw std::runtime_error("Sphere: cannot read profile");
    if(number(f.root(),"format_version")!=1)throw std::runtime_error("Sphere: unsupported version");
    if(number(f.root(),"image_width")!=context.imageSize.width||number(f.root(),"image_height")!=context.imageSize.height)throw std::runtime_error("Sphere: profile resolution differs from input");
    f["profile_id"]>>id_;std::string status;f["parameters_status"]>>status;f["intrinsics_source"]>>intrinsicsSource_;
    if(id_.empty()||(status!="placeholder"&&status!="calibrated"))throw std::runtime_error("Sphere: require explicit parameter status");
    std::string constraint="plane";if(!f["motion_constraint"].empty())f["motion_constraint"]>>constraint;
    if(constraint!="plane"&&constraint!="camera_xyz")throw std::runtime_error("Sphere: unknown motion_constraint");
    cameraXYZ_=constraint=="camera_xyz";
    auto synthetic=f["synthetic_only"];if(!synthetic.isInt()||(int(synthetic)!=0&&int(synthetic)!=1))throw std::runtime_error("Sphere: require synthetic_only 0/1");
    synthetic_=int(synthetic)!=0;calibrated_=status=="calibrated";corrected_=context.distortionCorrected;
    if(intrinsicsSource_=="auto")intrinsicsSource_=corrected_?"processing_calibration":"assumed_intrinsics";
    if(intrinsicsSource_=="processing_calibration"){
        if(!corrected_||context.processingMatrix.empty())throw std::runtime_error("Sphere: processing calibration unavailable");
        cv::Mat m;context.processingMatrix.convertTo(m,CV_64F);if(m.rows!=3||m.cols!=3||!cv::checkRange(m))throw std::runtime_error("Sphere: invalid K");
        for(int y=0;y<3;++y)for(int x=0;x<3;++x)k_(y,x)=m.at<double>(y,x);
    }else if(intrinsicsSource_=="assumed_intrinsics"){
        if(corrected_)throw std::runtime_error("Sphere: cannot mix raw assumed K with corrected pixels");
        auto a=f["assumed_intrinsics"];k_=cv::Matx33d(number(a,"fx_px"),0,number(a,"cx_px"),0,number(a,"fy_px"),number(a,"cy_px"),0,0,1);
    }else throw std::runtime_error("Sphere: unknown intrinsics_source");
    if(k_(0,0)<=0||k_(1,1)<=0||std::abs(k_(2,0))+std::abs(k_(2,1))+std::abs(k_(2,2)-1)>1e-12)throw std::runtime_error("Sphere: invalid camera matrix");
    if(calibrated_&&(synthetic_||context.syntheticCalibration||!corrected_))throw std::runtime_error("Sphere: calibrated status requires nonsynthetic camera and geometry");
    inverseK_=k_.inv();radius_=number(f.root(),"ball_diameter_m")/2;
    if(radius_<=0||radius_>1)throw std::runtime_error("Sphere: invalid ball diameter");
    auto p=f["motion_plane"];origin_=vector3(p,"origin_camera_m");axisX_=vector3(p,"axis_x_camera");axisY_=vector3(p,"axis_y_camera");
    if(std::abs(cv::norm(axisX_)-1)>1e-6||std::abs(cv::norm(axisY_)-1)>1e-6||std::abs(axisX_.dot(axisY_))>1e-6)throw std::runtime_error("Sphere: plane axes must be orthonormal");
    jerkPsd=number(f.root(),"jerk_psd_m2_s5");edgeSigma=number(f.root(),"edge_sigma_px");minimumArc=number(f.root(),"minimum_arc_degrees");
    if(jerkPsd<=0||edgeSigma<=0||minimumArc<150||minimumArc>350)throw std::runtime_error("Sphere: invalid dynamic/observation thresholds");
    if(!cameraXYZ_)project({0,0});
}
cv::Vec3d SphereGeometry::cameraCenter(cv::Point2d xy)const{return origin_+axisX_*xy.x+axisY_*xy.y;}
cv::Point2d SphereGeometry::planeComponents(cv::Vec3d v)const{return {axisX_.dot(v),axisY_.dot(v)};}
cv::Point2d SphereGeometry::planeCoordinates(cv::Vec3d c)const{return planeComponents(c-origin_);}
double SphereGeometry::normalOffset(cv::Vec3d c)const{return axisX_.cross(axisY_).dot(c-origin_);}
SphereProjection SphereGeometry::project(cv::Point2d xy)const{return projectCamera(cameraCenter(xy));}
SphereProjection SphereGeometry::projectCamera(cv::Vec3d c)const{
    if(!std::isfinite(cv::norm(c))||c[2]<=radius_*1.01)throw std::runtime_error("Sphere: sphere intersects camera plane");
    // q^T B q=0 is the cone of rays tangent to the known sphere.
    cv::Matx33d b=cv::Matx33d::eye()*(c.dot(c)-radius_*radius_)-c*c.t();
    cv::Matx33d q=inverseK_.t()*b*inverseK_;
    cv::Matx22d a(q(0,0),q(0,1),q(1,0),q(1,1));cv::Vec2d v(q(0,2),q(1,2));
    auto h=-(a.inv()*v);double size=v.dot(a.inv()*v)-q(2,2);
    auto shape=a.inv()*size;cv::Mat values,vectors;cv::eigen(cv::Mat(shape),values,vectors);
    if(values.at<double>(1)<=0)throw std::runtime_error("Sphere: invalid projected conic");
    double major=std::sqrt(values.at<double>(0)),minor=std::sqrt(values.at<double>(1));
    SphereProjection out;out.ellipseCenter={h[0],h[1]};auto center=k_*c;
    out.centerProjection={center[0]/center[2],center[1]/center[2]};
    double angle=std::atan2(vectors.at<double>(0,1),vectors.at<double>(0,0))*180/CV_PI;
    out.ellipse=cv::RotatedRect(cv::Point2f(float(h[0]),float(h[1])),cv::Size2f(float(2*major),float(2*minor)),float(angle));
    out.areaRadius=std::sqrt(major*minor);out.majorRadius=major;return out;
}
cv::Point2d SphereGeometry::initialize(cv::Point2d pixel,double radius)const{
    return planeCoordinates(initializeCamera(pixel,radius));
}
cv::Vec3d SphereGeometry::initializeCamera(cv::Point2d pixel,double radius)const{
    if(!(radius>2))throw std::runtime_error("Sphere: invalid initial radius");
    double z=std::sqrt(k_(0,0)*k_(1,1))*radius_/radius;
    return (inverseK_*cv::Vec3d(pixel.x,pixel.y,1))*z;
}
double SphereGeometry::edgeResidual(cv::Point2d pixel,cv::Point2d xy,cv::Vec2d* jacobian)const{
    cv::Vec3d derivative;double residual=edgeResidualCamera(pixel,cameraCenter(xy),jacobian?&derivative:nullptr);
    if(jacobian)*jacobian={derivative.dot(axisX_),derivative.dot(axisY_)};
    return residual;
}
double SphereGeometry::edgeResidualCamera(cv::Point2d pixel,cv::Vec3d c,cv::Vec3d* jacobian)const{
    if(jacobian)*jacobian={0,0,0};
    auto ray=inverseK_*cv::Vec3d(pixel.x,pixel.y,1);
    double cc=c.dot(c)-radius_*radius_,cr=c.dot(ray),rr=ray.dot(ray);
    auto br=ray*cc-c*cr;
    cv::Vec3d du(inverseK_(0,0),inverseK_(1,0),inverseK_(2,0)),dv(inverseK_(0,1),inverseK_(1,1),inverseK_(2,1));
    double gradient=2*std::hypot(du.dot(br),dv.dot(br));if(gradient<1e-15)return 1e9;
    if(jacobian)*jacobian=(c*rr-ray*cr)*(2/gradient);
    // Sampson distance; denominator is frozen within each Gauss-Newton linearization.
    return (cc*rr-cr*cr)/gradient;
}
std::string SphereGeometry::metadataJson()const{
    cv::FileStorage f("",cv::FileStorage::WRITE|cv::FileStorage::MEMORY|cv::FileStorage::FORMAT_JSON);
    f<<"profile_id"<<id_<<"parameters_status"<<(calibrated_?"calibrated":"placeholder")<<"synthetic_only"<<int(synthetic_)
     <<"intrinsics_source"<<intrinsicsSource_<<"coordinate_domain"<<(corrected_?"rectified_pixels":"raw_pixels_assuming_zero_distortion")
     <<"camera_matrix"<<cv::Mat(k_)<<"ball_diameter_m"<<2*radius_<<"plane_origin_camera_m"<<cv::Mat(origin_)
     <<"axis_x_camera"<<cv::Mat(axisX_)<<"axis_y_camera"<<cv::Mat(axisY_)<<"projection"<<"exact pinhole sphere tangent cone"
     <<"motion_constraint"<<(cameraXYZ_?"camera_xyz":"plane")<<"state_dimensions"<<(cameraXYZ_?9:6)
     <<"state"<<(cameraXYZ_?"camera XYZ,VXYZ,AXYZ; XY outputs projected into configured reference frame":"X,Y,VX,VY,AX,AY relative to configured plane frame")<<"minimum_arc_degrees"<<minimumArc
     <<"rolling_shutter_corrected"<<0<<"uncertainty_scope"<<"conditional tracking only; excludes lens, radius, extrinsic and timing parameter errors";
    return f.releaseAndGetString();
}

SphereMotion::SphereMotion(const SphereGeometry& g,cv::Point2d center,double radius):geometry_(g),dimensions_(g.cameraXYZ()?3:2),x_(cv::Mat::zeros(3*dimensions_,1,CV_64F)),p_(cv::Mat::zeros(3*dimensions_,3*dimensions_,CV_64F)){
    if(g.cameraXYZ()){auto initial=g.initializeCamera(center,radius);for(int i=0;i<3;++i)x_.at<double>(i)=initial[i];}
    else{auto initial=g.initialize(center,radius);x_.at<double>(0)=initial.x;x_.at<double>(1)=initial.y;}
    double variance[3]={.01,1,25};for(int i=0;i<3*dimensions_;++i)p_.at<double>(i,i)=variance[i/dimensions_];
}
cv::Vec3d SphereMotion::stateCamera(const cv::Mat& s,int offset)const{
    if(dimensions_==3)return {s.at<double>(offset),s.at<double>(offset+1),s.at<double>(offset+2)};
    cv::Point2d v(s.at<double>(offset),s.at<double>(offset+1));
    return geometry_.cameraCenter(v)-(offset?geometry_.cameraCenter({0,0}):cv::Vec3d(0,0,0));
}
cv::Vec3d SphereMotion::cameraPosition()const{return stateCamera(x_,0);}
cv::Vec3d SphereMotion::cameraVelocity()const{return stateCamera(x_,dimensions_);}
cv::Vec3d SphereMotion::cameraAcceleration()const{return stateCamera(x_,2*dimensions_);}
cv::Vec3d SphereMotion::cameraForecast(double h)const{return cameraPosition()+cameraVelocity()*h+cameraAcceleration()*(.5*h*h);}
cv::Point2d SphereMotion::position()const{return dimensions_==2?cv::Point2d(x_.at<double>(0),x_.at<double>(1)):geometry_.planeCoordinates(cameraPosition());}
cv::Point2d SphereMotion::velocity()const{return dimensions_==2?cv::Point2d(x_.at<double>(2),x_.at<double>(3)):geometry_.planeComponents(cameraVelocity());}
cv::Point2d SphereMotion::acceleration()const{return dimensions_==2?cv::Point2d(x_.at<double>(4),x_.at<double>(5)):geometry_.planeComponents(cameraAcceleration());}
bool SphereMotion::predict(double dt){
    if(!std::isfinite(dt)||dt<0||dt>1)throw std::runtime_error("Sphere: invalid prediction dt");
    int d=dimensions_,n=3*d;cv::Mat f=cv::Mat::eye(n,n,CV_64F),q=cv::Mat::zeros(n,n,CV_64F);
    double factors[3][3]={{std::pow(dt,5)/20,std::pow(dt,4)/8,std::pow(dt,3)/6},{std::pow(dt,4)/8,std::pow(dt,3)/3,dt*dt/2},{std::pow(dt,3)/6,dt*dt/2,dt}};
    for(int axis=0;axis<d;++axis){f.at<double>(axis,axis+d)=dt;f.at<double>(axis,axis+2*d)=dt*dt/2;f.at<double>(axis+d,axis+2*d)=dt;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)q.at<double>(axis+d*i,axis+d*j)=factors[i][j]*geometry_.jerkPsd;}
    cv::Mat previous=x_.clone();x_=f*x_;p_=f*p_*f.t()+q;
    try{projection();}catch(const std::exception&){x_=previous;for(int i=d;i<n;++i)x_.at<double>(i)=0;
        p_=cv::Mat::eye(n,n,CV_64F);return false;}
    return true;
}
SphereUpdate SphereMotion::update(const std::vector<ArcEdge>& points){
    SphereUpdate out;if(points.size()<20)return out;
    cv::Mat info=p_.inv(cv::DECOMP_SVD),prior=x_.clone(),candidate=x_.clone(),h;
    int d=dimensions_,n=3*d;
    auto residual=[&](cv::Point2d pixel,const cv::Mat& state,cv::Mat& j){
        j=cv::Mat::zeros(n,1,CV_64F);
        if(d==3){cv::Vec3d derivative;double e=geometry_.edgeResidualCamera(pixel,stateCamera(state,0),&derivative);
            for(int i=0;i<3;++i)j.at<double>(i)=derivative[i];return e;}
        cv::Vec2d derivative;double e=geometry_.edgeResidual(pixel,{state.at<double>(0),state.at<double>(1)},&derivative);
        j.at<double>(0)=derivative[0];j.at<double>(1)=derivative[1];return e;
    };
    auto assemble=[&](const cv::Mat& state,cv::Mat& matrix,cv::Mat& gradient){
        matrix=info.clone();gradient=info*(state-prior);
        for(auto p:points){cv::Mat j;double e=residual({p.x,p.y},state,j);
            double weight=std::min(1.,.8/std::max(1e-9,std::abs(e)))/(geometry_.edgeSigma*geometry_.edgeSigma);
            matrix+=weight*j*j.t();gradient+=weight*j*e;}
    };
    for(int iter=0;iter<8;++iter){cv::Mat gradient,step;assemble(candidate,h,gradient);
        if(!cv::solve(h,-gradient,step,cv::DECOMP_SVD))return out;
        candidate+=step;try{geometry_.projectCamera(stateCamera(candidate,0));}catch(const std::exception&){return out;}
        if(cv::norm(step)<1e-7)break;}
    auto projection=geometry_.projectCamera(stateCamera(candidate,0));
    double sum=0;std::vector<double> angles;cv::Mat data=cv::Mat::zeros(d,d,CV_64F);
    for(auto p:points){cv::Mat derivative;double e=residual({p.x,p.y},candidate,derivative);if(std::abs(e)>1.2)continue;
        ++out.inliers;sum+=e*e;angles.push_back(std::atan2(p.y-projection.ellipseCenter.y,p.x-projection.ellipseCenter.x));
        auto j=derivative.rowRange(0,d);data+=j*j.t();}
    if(out.inliers<20)return out;
    std::sort(angles.begin(),angles.end());double gap=angles.front()+2*CV_PI-angles.back();for(size_t i=1;i<angles.size();++i)gap=std::max(gap,angles[i]-angles[i-1]);
    out.spanDegrees=(2*CV_PI-gap)*180/CV_PI;out.rms=std::sqrt(sum/out.inliers);
    cv::Mat eig;cv::eigen(data,eig);out.condition=eig.at<double>(0)/std::max(1e-12,eig.at<double>(d-1));
    if(out.spanDegrees<geometry_.minimumArc||out.rms>.65||out.inliers<int(.75*points.size())||out.condition>1e6)return out;
    cv::Mat gradient;assemble(candidate,h,gradient);auto covariance=h.inv(cv::DECOMP_SVD);
    x_=candidate;p_=(covariance+covariance.t())*.5;for(int i=0;i<d;++i)p_.at<double>(i,i)+=1e-10;
    out.accepted=true;return out;
}
double SphereMotion::majorSigma(int offset)const{cv::Mat eig;cv::eigen(p_(cv::Rect(offset,offset,dimensions_,dimensions_)),eig);return std::sqrt(std::max(0.,eig.at<double>(0)));}
double SphereMotion::positionSigma()const{return majorSigma(0);}
double SphereMotion::velocitySigma()const{return majorSigma(dimensions_);}
double SphereMotion::accelerationSigma()const{return majorSigma(2*dimensions_);}
cv::Mat SphereMotion::cameraPositionCovariance()const{
    auto position=p_(cv::Rect(0,0,dimensions_,dimensions_));
    if(dimensions_==3)return position.clone();
    auto o=geometry_.cameraCenter({0,0}),ex=geometry_.cameraCenter({1,0})-o,ey=geometry_.cameraCenter({0,1})-o;
    cv::Mat axes=(cv::Mat_<double>(3,2)<<ex[0],ey[0],ex[1],ey[1],ex[2],ey[2]);
    return axes*position*axes.t();
}
