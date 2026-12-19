#include "rail_outline.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>

namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start){
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
glint::Rig readCamera(const char* path){
    cv::FileStorage f(path,cv::FileStorage::READ);
    if(!f.isOpened())throw std::runtime_error("Cannot read camera profile");
    glint::Rig rig;
    rig.width=int(f["width"]);rig.height=int(f["height"]);rig.radius=double(f["radius"]);
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)rig.k(i,j)=double(f["k"][i][j]);
    for(auto d:f["distortion"])rig.distortion.push_back(double(d));
    if(rig.width<20||rig.height<20||rig.k(0,0)<=0||rig.k(1,1)<=0||rig.radius<=0||
       !std::isfinite(rig.radius))throw std::runtime_error("Invalid camera profile");
    return rig;
}
glint::Rig reduced(const glint::Rig& rig,int width){
    auto out=rig;out.width=width;out.height=cvRound(double(width)/rig.width*rig.height);
    double x=double(out.width)/rig.width,y=double(out.height)/rig.height;
    out.k(0,0)*=x;out.k(1,1)*=y;
    out.k(0,2)=(rig.k(0,2)+.5)*x-.5;out.k(1,2)=(rig.k(1,2)+.5)*y-.5;
    return out;
}
}

int main(int argc,char** argv)try{
    if(argc<6||argc>8)throw std::runtime_error("outline_resolution_probe VIDEO TRACK CAMERA TRUTH OUT_CSV [CV_THREADS [verify-gray]]");
    const bool verifyGray=argc==8&&std::string_view(argv[7])=="verify-gray";
    if(argc==8&&!verifyGray)throw std::runtime_error("Expected verify-gray");
    if(argc>=7){
        int threads=std::stoi(argv[6]);
        if(threads<1)throw std::runtime_error("Expected a positive thread count");
        cv::setNumThreads(threads);
    }
    const auto track=rail::Config::read(argv[2]);
    const auto rig=readCamera(argv[3]),small=reduced(rig,800);
    if(rig.width<small.width)throw std::runtime_error("Expected camera width >= 800");
    cv::VideoCapture video(argv[1],cv::CAP_FFMPEG);
    std::ifstream truth(argv[4]);
    std::ofstream out(argv[5]);
    if(!video.isOpened()||!truth||!out)throw std::runtime_error("Cannot open test streams");
    out<<std::setprecision(12)<<"frame,truth_s_m,diameter_px,global_status,global_ms,global_s_m,"
        "local_status,local_ms,local_s_m,coarse_status,coarse_ms,coarse_s_m,refined_status,total_two_stage_ms,refined_s_m\n";
    std::string line;
    if(!std::getline(truth,line))throw std::runtime_error("Missing truth header");
    int frameId=0;
    cv::Mat frame,thumbnail;
    for(;std::getline(truth,line);++frameId){
        for(auto& c:line)if(c==',')c=' ';
        std::istringstream row(line);
        int index;double s,theta;
        if(!(row>>index>>s>>theta)||index!=frameId||!video.read(frame)||
           frame.cols!=rig.width||frame.rows!=rig.height||frame.type()!=CV_8UC3)
            throw std::runtime_error("Mismatched frame and fixture truth");
        outline::Diagnostics global,local,coarse,refined;
        auto start=Clock::now();
        auto full=outline::acquire(frame,rig,track,theta,&global);
        double globalMs=elapsed(start);
        // Known near-lock position only for the local hot-path timing control.
        start=Clock::now();
        auto near=outline::observe(frame,rig,track,theta,s,&local);
        double localMs=elapsed(start);
        // The two-stage search never receives truth position.
        start=Clock::now();
        cv::resize(frame,thumbnail,{small.width,small.height},0,0,cv::INTER_AREA);
        auto rough=outline::acquire(thumbnail,small,track,theta,&coarse);
        double coarseMs=elapsed(start);
        std::optional<outline::Observation> fine;
        if(rough)fine=outline::observe(frame,rig,track,theta,rough->s,&refined);
        double totalMs=elapsed(start);
        out<<index<<','<<s<<','<<local.diameterPx<<','<<global.status<<','<<globalMs<<',';
        if(full)out<<full->s;
        out<<','<<local.status<<','<<localMs<<',';
        if(near)out<<near->s;
        out<<','<<coarse.status<<','<<coarseMs<<',';
        if(rough)out<<rough->s;
        out<<','<<(rough?refined.status:"not_run")<<','<<totalMs<<',';
        if(fine)out<<fine->s;
        if(verifyGray){
            cv::Mat gray;
            cv::cvtColor(frame,gray,cv::COLOR_BGR2GRAY);
            auto same=[](const auto& a,const auto& b){
                return a.has_value()==b.has_value()&&(!a||std::abs(a->s-b->s)<1e-12);
            };
            if(!same(full,outline::acquire(gray,rig,track,theta))||
               !same(near,outline::observe(gray,rig,track,theta,s)))
                throw std::runtime_error("Gray/BGR outline results disagree");
        }
        out<<'\n';
    }
    if(!frameId||video.read(frame))throw std::runtime_error("Unexpected video frame count");
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
