#include "sphere_motion.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

static void check(bool value,const char* text){if(!value)throw std::runtime_error(text);}
static std::vector<ArcEdge> tangentPoints(cv::Vec3d center,double f=692.820323027551){
    constexpr double r=.02;auto axis=center/cv::norm(center);
    cv::Vec3d e1=axis.cross(cv::Vec3d(0,1,0));e1/=cv::norm(e1);auto e2=axis.cross(e1);
    double alpha=std::asin(r/cv::norm(center));std::vector<ArcEdge> points;
    for(int i=0;i<128;++i){double a=2*CV_PI*i/128;auto ray=axis*std::cos(alpha)+(e1*std::cos(a)+e2*std::sin(a))*std::sin(alpha);
        points.push_back({float(400+f*ray[0]/ray[2]),float(300+f*ray[1]/ray[2]),80,1,1});}return points;
}
int main(int argc,char** argv)try{
    check(argc==3,"plane and camera profiles required");SphereGeometry geometry(argv[1],{{800,600},cv::Mat(),false,false});
    auto projection=geometry.project({.12,.32});auto c=geometry.cameraCenter({.12,.32});
    check(cv::norm(projection.centerProjection-projection.ellipseCenter)>1,"off-axis center eccentricity disappeared");
    check(cv::norm(c)>c[2],"slant range incorrectly equals optical depth");
    auto points=tangentPoints(c);for(auto p:points)check(std::abs(geometry.edgeResidual({p.x,p.y},{.12,.32}))<1e-3,"independent tangent ray does not match conic");
    SphereMotion exact(geometry,projection.ellipseCenter,projection.areaRadius);auto update=exact.update(points);
    check(update.accepted,"complete off-axis contour rejected");check(cv::norm(exact.position()-cv::Point2d(.12,.32))<1e-5,"off-axis metric position recovery failed");
    double maxPosition=0;std::vector<double> velocityErrors,accelerationErrors;
    auto initial=geometry.project({0,.3});SphereMotion moving(geometry,initial.ellipseCenter,initial.areaRadius);
    for(int i=0;i<240;++i){double t=i/30.;cv::Point2d p(.12*std::sin(.6*t),.3+.04*std::sin(1.3*t));
        cv::Point2d v(.072*std::cos(.6*t),.052*std::cos(1.3*t)),a(-.0432*std::sin(.6*t),-.0676*std::sin(1.3*t));
        check(moving.predict(i?1./30:0),"physical state prediction failed");check(moving.update(tangentPoints(geometry.cameraCenter(p))).accepted,"moving exact silhouette rejected");
        if(i>=30){maxPosition=std::max(maxPosition,cv::norm(moving.position()-p));velocityErrors.push_back(cv::norm(moving.velocity()-v));accelerationErrors.push_back(cv::norm(moving.acceleration()-a));}}
    std::sort(velocityErrors.begin(),velocityErrors.end());std::sort(accelerationErrors.begin(),accelerationErrors.end());
    check(maxPosition<.0002,"metric position tracking error");check(velocityErrors[199]<.01,"metric velocity tracking error");check(accelerationErrors[199]<.2,"metric acceleration tracking error");
    SphereGeometry camera(argv[2],{{800,600},cv::Mat(),false,false});check(camera.cameraXYZ(),"camera constraint not selected");
    cv::Vec3d offPlane(.09,.008,.28);auto image=camera.projectCamera(offPlane);auto tangent=tangentPoints(offPlane,866.0254037844387);
    SphereMotion free(camera,image.ellipseCenter,image.areaRadius);check(free.update(tangent).accepted,"off-plane sphere rejected");
    check(cv::norm(free.cameraPosition()-offPlane)<1e-5,"camera XYZ recovery failed");
    check(std::abs(camera.normalOffset(free.cameraPosition())-.008)<1e-5,"normal offset lost");
    check(cv::norm(free.position()-cv::Point2d(.09,.32))<1e-5,"reference coordinates incorrect");
    // A calibrated plane constraint cannot explain an actual 8 mm normal displacement.
    auto planeImage=geometry.projectCamera(offPlane);SphereMotion constrained(geometry,planeImage.ellipseCenter,planeImage.areaRadius);
    check(!constrained.update(tangentPoints(offPlane)).accepted,"hard-plane negative control accepted off-plane sphere");
    auto start3d=camera.projectCamera({0,.006,.32});SphereMotion moving3d(camera,start3d.ellipseCenter,start3d.areaRadius);
    double maximumCameraError=0;
    for(int i=0;i<240;++i){double t=i/30.;cv::Vec3d c(.07*std::sin(.8*t),.006+.004*std::sin(1.1*t),.3+.02*std::cos(.9*t));
        check(moving3d.predict(i?1./30:0),"camera dynamics prediction failed");
        check(moving3d.update(tangentPoints(c,866.0254037844387)).accepted,"3D trajectory rejected");
        if(i>=30)maximumCameraError=std::max(maximumCameraError,cv::norm(moving3d.cameraPosition()-c));
        check(cv::norm(moving3d.forecast(.1)-camera.planeCoordinates(moving3d.cameraForecast(.1)))<1e-10,"forecast frames disagree");}
    check(maximumCameraError<.0003,"camera XYZ tracking error");
    std::cout<<"PASS: independent tangent rays, off-axis geometry, 6/9-state dynamics, off-plane recovery and negative control\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
