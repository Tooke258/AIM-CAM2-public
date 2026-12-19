#include "arc_motion.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

static void check(bool value,const char* message){if(!value)throw std::runtime_error(message);}
static std::vector<ArcEdge> contour(cv::Point2d center,double radius,double span=360){
    std::vector<ArcEdge> edges;
    int n=span==360?128:int(128*span/360);
    for(int i=0;i<n;++i){double a=(span==360?360.*i/n:-span/2+span*i/(n-1))*CV_PI/180;
        edges.push_back({float(center.x+radius*std::cos(a)),float(center.y+radius*std::sin(a)),80,1,1});}
    return edges;
}
int main()try{
    ArcMotion adaptive({400,300},800*.02/.6,true);
    double maximumError=0;
    for(int i=0;i<240;++i){double t=i/30.,radius=16/(.6+.16*std::sin(1.8*t));
        adaptive.predict(i?1./30:0);auto update=adaptive.update(contour({400,300},radius));
        check(update.accepted,"full contour scale tracking rejected");
        maximumError=std::max(maximumError,std::abs(adaptive.radius()-radius));
        check(std::isfinite(adaptive.radiusRate())&&adaptive.radiusSigma()>0,"invalid radius diagnostics");
    }
    check(maximumError<.1,"adaptive scale model lag exceeds 0.1 px on analytic contour");
    ArcMotion weak({400,300},28,true);weak.predict(0);
    check(!weak.update(contour({400,300},28,90)).accepted,"weak curvature must not use a strong scale prior to claim an observation");
    ArcMotion slow({400,300},28);
    for(int i=0;i<60;++i){slow.predict(i?1./30:0);check(slow.update(contour({400,300},28)).accepted,"default constant-radius regression");}
    check(std::abs(slow.radius()-28)<1e-4,"default radius shifted");
    std::cout<<"PASS: variable scale, radius diagnostics, weak-curvature rejection and default-radius regression\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
