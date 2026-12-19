#include "rail_outline.hpp"
#include <opencv2/videoio.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

int main(int argc,char** argv)try{
    if(argc!=8&&argc!=9)throw std::runtime_error("outline_radius_probe VIDEO TRACK TRUTH RADIUS_M CONTRAST FRAMES_CSV CURVE_CSV [CAMERA_JSON]");
    const auto track=rail::Config::read(argv[2]);
    const double radius=std::stod(argv[4]);
    if(!std::isfinite(radius)||radius<=0)throw std::runtime_error("Invalid sphere radius");
    glint::Rig rig;
    rig.radius=radius;
    rig.k={866.0254,0,399.5,0,866.0254,299.5,0,0,1};
    rig.distortion={-.13,.035,.001,-.001,0.};
    if(argc==9){
        cv::FileStorage file(argv[8],cv::FileStorage::READ);
        if(!file.isOpened())throw std::runtime_error("Cannot read camera calibration");
        rig.width=int(file["width"]);rig.height=int(file["height"]);
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)rig.k(i,j)=double(file["k"][i][j]);
        rig.distortion.clear();
        for(auto d:file["distortion"])rig.distortion.push_back(double(d));
        if(rig.width<=0||rig.height<=0||!(rig.k(0,0)>0)||!(rig.k(1,1)>0)||
           (!rig.distortion.empty()&&rig.distortion.size()!=4&&rig.distortion.size()!=5&&rig.distortion.size()!=8))
            throw std::runtime_error("Invalid camera calibration");
    }
    cv::VideoCapture video(argv[1],cv::CAP_FFMPEG);
    std::ifstream truth(argv[3]);
    std::ofstream frames(argv[6]),curve(argv[7]);
    if(!video.isOpened()||!truth||!frames||!curve)throw std::runtime_error("Cannot open radius study streams");
    frames<<std::setprecision(12)<<"frame,radius_m,contrast,truth_s_m,theta_rad,diameter_px,global_status,global_s_m,global_ms,local_status,local_s_m\n";
    curve<<std::setprecision(12)<<"frame,offset_mm,score,support,perimeter_valid\n";
    std::string line;
    if(!std::getline(truth,line))throw std::runtime_error("Missing truth header");
    int frameId=0;
    for(;std::getline(truth,line);++frameId){
        for(auto& c:line)if(c==',')c=' ';
        std::istringstream row(line);
        int index;double s,theta;
        cv::Mat frame;
        if(!(row>>index>>s>>theta)||index!=frameId||!video.read(frame)||
           frame.cols!=rig.width||frame.rows!=rig.height||frame.type()!=CV_8UC3)
            throw std::runtime_error("Mismatched frame and fixture truth");
        outline::Diagnostics global,local;
        local.captureCurve=true;
        // Global search never receives truth position; the second call samples
        // the objective in a window about truth for diagnosis only.
        auto start=std::chrono::steady_clock::now();
        auto found=outline::acquire(frame,rig,track,theta,&global);
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        auto oracle=outline::observe(frame,rig,track,theta,s,&local);
        frames<<index<<','<<radius<<','<<argv[5]<<','<<s<<','<<theta<<','<<local.diameterPx<<','<<global.status<<',';
        if(found)frames<<found->s;
        frames<<','<<ms<<','<<local.status<<',';
        if(oracle)frames<<oracle->s;
        frames<<'\n';
        for(auto p:local.curve)curve<<index<<','<<(p.s-s)*1000<<','<<p.score<<','<<p.support<<','<<p.perimeterValid<<'\n';
    }
    cv::Mat extra;
    if(!frameId||video.read(extra))throw std::runtime_error("Unexpected number of video frames");
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
