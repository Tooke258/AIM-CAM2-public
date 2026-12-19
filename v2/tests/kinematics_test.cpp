#include "kinematics.hpp"
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace fs=std::filesystem;
static void require(bool value,const char* label){if(!value)throw std::runtime_error(label);}
static void near(double actual,double expected,double tolerance,const char* label){if(!std::isfinite(actual)||std::abs(actual-expected)>tolerance)throw std::runtime_error(std::string(label)+": "+std::to_string(actual)+" != "+std::to_string(expected));}
static std::string replace(std::string text,const std::string& a,const std::string& b){auto i=text.find(a);require(i!=std::string::npos,"Fixture token not found");text.replace(i,a.size(),b);return text;}
static fs::path write(const std::string& name,const std::string& text){fs::create_directories("kinematics-test-data");fs::path path=fs::path("kinematics-test-data")/name;std::ofstream(path)<<text;return path;}
static void rejects(const std::function<void()>& action){bool rejected=false;try{action();}catch(const std::exception&){rejected=true;}require(rejected,"Expected explicit invalid-profile rejection");}

int main(int argc,char** argv)try{
    require(argc==2,"Require profile path");std::ifstream f(argv[1]);std::stringstream buffer;buffer<<f.rdbuf();std::string source=buffer.str();
    KinematicsCamera camera{{800,600},cv::Mat(),false,false};PlanarKinematics flat(argv[1],camera);
    cv::Point2d p(440,320),v(100,-50),a(20,40);double h=1./30;
    auto next=p+v*h+a*(.5*h*h);cv::Matx22d covariance(4,1,1,9);
    auto q=flat.evaluate(p,v,a,next,28,covariance,true,true);
    require(q.available&&q.modelStateValid&&q.predictionValid&&q.directionValid,"Valid conditional model state");
    require(!q.parametersCalibrated&&flat.placeholder(),"Placeholder must never claim calibrated parameters");
    near(q.position.x,.03,1e-12,"Plane X");near(q.position.y,-.015,1e-12,"Y-up convention");
    near(q.velocity.x,.075,1e-12,"Velocity X");near(q.velocity.y,.0375,1e-12,"Velocity Y");
    near(q.acceleration.x,.015,1e-12,"Acceleration X");near(q.acceleration.y,-.03,1e-12,"Acceleration Y");
    near(q.speed,std::hypot(.075,.0375),1e-12,"Speed magnitude");near(q.headingDegrees,26.565051177078,1e-9,"Heading degrees");
    near(q.accelerationMagnitude,std::hypot(.015,.03),1e-12,"Vector acceleration magnitude");near(q.tangentialAcceleration,0,1e-12,"Signed speed derivative");
    near(q.next.x,(next.x-400)*.00075,1e-12,"Map actual pixel forecast");
    near(q.trackingPositionSigma,.00075*std::sqrt((13+std::sqrt(29.))/2),1e-12,"Covariance Jacobian");
    near(q.expectedRadiusApprox,800*.02/.6,1e-12,"Radius diagnostic");near(q.radiusRatio,1.05,1e-12,"Radius consistency ratio");
    auto stationary=flat.evaluate(p,{0,0},a,p,28,covariance,true,true);
    require(!stationary.directionValid&&std::isnan(stationary.headingDegrees)&&std::isnan(stationary.tangentialAcceleration),"Stationary heading must be invalid");
    auto warmup=flat.evaluate(p,v,a,next,28,covariance,false,true);
    require(warmup.available&&!warmup.modelStateValid&&!warmup.predictionValid&&!warmup.directionValid,"Warmup flags");
    require(!flat.evaluate({1e9,0},v,a,next,28,covariance,true,true).available,"Grazing geometry must be unavailable");
    auto diameterPath=write("different-diameter.json",replace(source,"\"ball_diameter_m\": 0.04","\"ball_diameter_m\": 0.08"));
    auto other=PlanarKinematics(diameterPath.string(),camera).evaluate(p,v,a,next,28,covariance,true,true);
    near(other.position.x,q.position.x,1e-12,"Diameter must not double-scale position");near(other.expectedRadiusApprox,q.expectedRadiusApprox*2,1e-12,"Diameter changes diagnostic");

    auto tiltedPath=write("tilted.json",replace(source,"\"axis_x_camera\": [1.0, 0.0, 0.0]","\"axis_x_camera\": [0.8660254037844386, 0.0, 0.5]"));
    PlanarKinematics tilted(tiltedPath.string(),camera);
    for(bool accelerated:{false,true}){
        auto world=[&](double t){return cv::Point2d(.1+.15*t+(accelerated?.5*.08*t*t:0),.05-.06*t+(accelerated?.5*.02*t*t:0));};
        auto project=[&](double t){auto w=world(t);double cx=.8660254037844386*w.x,cy=-w.y,cz=.6+.5*w.x;return cv::Point2d(800*cx/cz+400,800*cy/cz+300);};
        double t=.7,epsilon=.001;auto pixel=project(t),left=project(t-epsilon),right=project(t+epsilon);
        auto pv=(right-left)*(1/(2*epsilon)),pa=(right+left-pixel*2)*(1/(epsilon*epsilon));
        auto mapped=tilted.evaluate(pixel,pv,pa,project(t+h),28,cv::Matx22d::eye(),true,true);
        require(mapped.available,"Tilted plane intersection");
        near(mapped.position.x,world(t).x,1e-10,"Tilted position X");near(mapped.position.y,world(t).y,1e-10,"Tilted position Y");
        near(mapped.velocity.x,.15+(accelerated?.08*t:0),1e-5,"Tiltted velocity X");near(mapped.velocity.y,-.06+(accelerated?.02*t:0),1e-5,"Tilted velocity Y");
        near(mapped.acceleration.x,accelerated?.08:0,1e-4,"Perspective acceleration X");near(mapped.acceleration.y,accelerated?.02:0,1e-4,"Perspective acceleration Y");
        near(mapped.next.x,world(t+h).x,1e-10,"Tilted next position X");
    }
    KinematicsCamera calibratedCamera{{800,600},(cv::Mat_<double>(3,3)<<1000,0,410,0,900,290,0,0,1),true,false};
    auto calibratedPlaceholder=PlanarKinematics(argv[1],calibratedCamera).evaluate({450,315},v,a,next,28,covariance,true,true);
    near(calibratedPlaceholder.position.x,.024,1e-12,"Use rectified camera K");
    near(calibratedPlaceholder.position.y,-.6*25/900,1e-12,"Use rectified camera fy");
    require(!calibratedPlaceholder.parametersCalibrated,"Camera K alone must not verify placeholder plane");
    auto declaredPath=write("declared-calibrated.json",replace(source,"\"parameters_status\": \"placeholder\"","\"parameters_status\": \"calibrated\""));
    rejects([&]{PlanarKinematics bad(declaredPath.string(),camera);});
    require(PlanarKinematics(declaredPath.string(),calibratedCamera).parametersCalibrated(),"Explicit calibrated contract");
    auto synthetic=calibratedCamera;synthetic.syntheticCalibration=true;
    rejects([&]{PlanarKinematics bad(declaredPath.string(),synthetic);});
    auto wrongSize=camera;wrongSize.imageSize={640,480};rejects([&]{PlanarKinematics bad(argv[1],wrongSize);});
    auto zeroLens=write("zero-lens.json",replace(source,"\"focal_length_mm\": 4.0","\"focal_length_mm\": 0.0"));
    rejects([&]{PlanarKinematics bad(zeroLens.string(),camera);});
    auto wrongBasis=write("bad-basis.json",replace(source,"\"axis_y_camera\": [0.0, -1.0, 0.0]","\"axis_y_camera\": [1.0, 0.0, 0.0]"));
    rejects([&]{PlanarKinematics bad(wrongBasis.string(),camera);});
    auto wrongDomain=write("wrong-domain.json",replace(source,"\"intrinsics_source\": \"auto\"","\"intrinsics_source\": \"assumed_lens\""));
    rejects([&]{PlanarKinematics bad(wrongDomain.string(),calibratedCamera);});
    cv::FileStorage meta(flat.metadataJson(),cv::FileStorage::READ|cv::FileStorage::MEMORY|cv::FileStorage::FORMAT_JSON);
    require(int(meta["physical_parameters_calibrated"])==0,"Metadata status");
    std::cout<<"PASS: metric scale, axes, velocity/heading/acceleration, forecast, covariance, radius independence, tilted-plane finite differences, calibration-domain/status guards, low-speed and warmup validity\n";
    return 0;
}catch(const std::exception& error){std::cerr<<"FAIL: "<<error.what()<<'\n';return 1;}
