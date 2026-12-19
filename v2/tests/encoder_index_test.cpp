#include "bearing_track.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

static void check(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}
static void near(double x,double y){check(std::abs(x-y)<1e-12,"index angle mismatch");}
template<class F>static void reject(F f){bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}check(rejected,"invalid index input accepted");}
int main(int argc,char** argv)try{
    check(argc==3,"need directory and track config");std::filesystem::path dir=argv[1];std::filesystem::create_directories(dir);
    auto config=rail::Config::read(argv[2]);config.referenceMode="z_index";config.zeroTheta=.1;config.indexDirection=1;config.indexToleranceCounts=2;
    auto counts=dir/"counts.csv",events=dir/"index.csv";constexpr std::uint64_t epoch=18000000000000000000ULL;
    constexpr std::int64_t anchor=9007199254740993LL;
    {std::ofstream f(counts);f<<"timestamp_ticks,count,homed,direction_valid\n";
        for(int i=0;i<8;++i)f<<epoch+1000*i<<','<<anchor+i-1<<",1,1\n";}
    auto write=[&](const std::string& body){std::ofstream f(events);f<<"timestamp_ticks,count,direction,valid\n"<<body;};
    write("18000000000000000000,9007199254740992,-1,1\n18000000000000000500,9007199254740993,1,0\n18000000000000001000,9007199254740993,1,1\n18000000000000003000,9007199254740994,1,1\n18000000000000004000,9007199254741093,-1,1\n18000000000000005000,9007199254741003,1,1\n");
    rail::PitchStream stream(counts.string(),config,events.string());
    auto frame=[&](int i){FrameTime t;t.hardware=true;t.ticks=epoch+1000*i;t.time=t.eventRelative=i*.01;return t;};
    auto p=stream.sample(frame(0),100000);check(!p.valid&&p.reason=="waiting_for_index"&&p.count==anchor-1,"premature index reference");
    p=stream.sample(frame(1),100000);check(p.valid&&p.referenceValid&&p.referenceCount==anchor,"index not latched exactly");near(p.theta,.1);
    p=stream.sample(frame(2),100000);near(p.theta,.1+config.radiansPerCount());
    p=stream.sample(frame(3),100000);near(p.theta,.1+2*config.radiansPerCount());check(p.referenceCount==anchor,"repeated index changed origin");
    check(stream.sample(frame(4),100000).valid,"opposite approach caused mismatch");
    p=stream.sample(frame(5),100000);check(!p.valid&&!p.referenceValid&&p.reason=="index_mismatch","index mismatch not latched");
    check(stream.sample(frame(6),100000).reason=="index_mismatch","index fault cleared silently");
    write("");rail::PitchStream absent(counts.string(),config,events.string());check(absent.sample(frame(7),100000).reason=="waiting_for_index","header-only file bypassed homing");
    reject([&]{rail::PitchStream missing(counts.string(),config);});
    auto configured=config;configured.referenceMode="configured_zero";reject([&]{rail::PitchStream extra(counts.string(),configured,events.string());});
    write("1,0,0,1\n");reject([&]{rail::PitchStream bad(counts.string(),config,events.string());});
    write("1,0,1,1\n1,0,1,1\n");reject([&]{rail::PitchStream bad(counts.string(),config,events.string());});
    std::cout<<"PASS: causal Z-index latch, exact int64 origin, approach direction, no re-zero, mismatch fault and absent-index rejection\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
