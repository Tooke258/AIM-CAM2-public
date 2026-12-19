#include "frame_timebase.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs=std::filesystem;
static void check(bool b,const char* message){if(!b)throw std::runtime_error(message);}
static void near(double a,double b,double tolerance=1e-12){check(std::abs(a-b)<tolerance,"numeric timing mismatch");}
static void write(const fs::path& p,const std::string& s){std::ofstream f(p);f<<s;}
template<class F>static void reject(F f,const std::string& text){
    try{f();}catch(const std::exception& e){check(std::string(e.what()).find(text)!=std::string::npos,"unexpected rejection reason");return;}
    throw std::runtime_error("invalid timing accepted");
}
int main(int argc,char** argv)try{
    check(argc==2,"need test output directory");fs::path dir=argv[1];fs::create_directories(dir);
    auto csv=(dir/"ticks.csv").string(),profile=(dir/"profile.json").string();
    const std::string header="frame_index,frame_id,timestamp_ticks\n";
    const std::string unknown=R"({"format_version":1,"profile_id":"test","tick_hz":100000000.0,"nominal_fps":30.0,"event":"vsync_rising","exposure_mapping_status":"unknown","synthetic_only":1,"exposure_start_offset_us":-1000,"exposure_us":500})";
    write(profile,unknown);
    write(csv,header+"0,50,18000000000000000000\n1,51,18000000000003333333\n2,54,18000000000013333333\n");
    FrameTimebase t(csv,profile,60);auto a=t.sample(0,0),b=t.sample(1,100),c=t.sample(2,-1);
    near(a.time,0);near(b.dt,.03333333);near(c.dt,.1);near(c.time,.13333333);
    check(c.droppedBefore==2&&c.frameId==54&&c.ticks==18000000000013333333ULL,"uint64 frame/tick preservation");
    near(c.horizon,1./30);check(c.hardware&&!c.exposureMapped&&c.synthetic,"unknown mapping flags");
    t.finish(3,true);reject([&]{t.finish(2,true);},"longer");t.finish(2,false);
    reject([&]{t.sample(3,0);},"shorter");
    write(profile,R"({"format_version":1,"profile_id":"calibrated-fixture","tick_hz":100000000.0,"nominal_fps":30.0,"event":"first_href","exposure_mapping_status":"calibrated","synthetic_only":1,"exposure_start_offset_us":-1500,"exposure_us":500,"reference_raw_row":0})");
    FrameTimebase mapped(csv,profile,30);auto m=mapped.sample(0,0),n=mapped.sample(1,0);
    near(m.time,-.00125);near(n.time-m.time,n.dt);check(m.exposureMapped&&mapped.referenceRawRow()==0,"exposure mapping declaration");
    write(profile,unknown);write(csv,header+"0,1,1\n1,2,2\n");
    FrameTimebase fine(csv,profile,30);fine.sample(0,0);near(fine.sample(1,0).dt,1e-8,1e-18);
    auto bad=[&](const std::string& rows,const std::string& why){write(csv,header+rows);reject([&]{FrameTimebase t(csv,profile,30);},why);};
    bad("0,1,100\n1,2,100\n","increase strictly");
    bad("0,1,100\n1,1,200\n","increase strictly");
    bad("0,1,18446744073709551616\n","uint64");
    bad("0,1,-1\n","uint64");bad("1,1,1\n","contiguous");
    bad("0,1,0\n1,2,100000001\n","1 second");
    bad("0,1,1\n\n","row");
    reject([&]{FrameTimebase t(csv,"",30);},"together");
    write(csv,header+"0,1,0\n");write(profile,R"({"format_version":1,"profile_id":"bad","tick_hz":0,"nominal_fps":30,"event":"vsync_rising","exposure_mapping_status":"unknown","synthetic_only":0})");
    reject([&]{FrameTimebase t(csv,profile,30);},"tick_hz");
    write(profile,R"({"format_version":1,"profile_id":"bad","tick_hz":100000000.0,"nominal_fps":30,"event":"vsync_rising","exposure_mapping_status":"calibrated","synthetic_only":0})");
    reject([&]{FrameTimebase t(csv,profile,30);},"exposure_start_offset_us");
    FrameTimebase video("","",30);near(video.sample(0,12).time,12);near(video.sample(1,12+1./30).dt,1./30);
    near(video.sample(2,0).time,12+2./30);auto continued=video.sample(3,1000);
    near(continued.time,12+3./30);check(continued.source=="fps_fallback"&&!continued.exposureMapped,"stable PTS fallback");
    FrameTimebase invalidPts("","",30);near(invalidPts.sample(0,NAN).time,0);
    FrameTimebase gap("","",30);gap.sample(0,0);reject([&]{gap.sample(1,2);},"1 second");
    std::cout<<"PASS: uint64 precision, dropped frames, exposure declaration, CSV validation and monotonic PTS fallback\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
