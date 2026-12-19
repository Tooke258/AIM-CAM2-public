#include "bearing_track.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

static void check(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}
static void near(double x,double y,double tolerance=1e-9){check(std::abs(x-y)<tolerance,"numeric mismatch");}
template<class F>static void reject(F action){bool rejected=false;try{action();}catch(const std::exception&){rejected=true;}check(rejected,"invalid input accepted");}
int main(int argc,char** argv)try{
    check(argc==3,"need work directory and config");std::filesystem::create_directories(argv[1]);auto c=rail::Config::read(argv[2]);near(c.radiansPerCount(),CV_PI/2000);
    for(double theta:{-.9,-.4,0.,.5,.9})for(double s:{-.09,0.,.09}){
        cv::Vec2d u(std::cos(theta),std::sin(theta)),n(-u[1],u[0]);auto world=c.pivot+s*u+c.normalOffset*n;
        auto d=world-c.camera;double alpha=std::atan2(d[0],-d[1]);auto p=rail::intersect(alpha,theta,c);near(p.s,s);near(cv::norm(p.world-world),0);
        double step=1e-6;near(p.dAlpha,(rail::intersect(alpha+step,theta,c).s-rail::intersect(alpha-step,theta,c).s)/(2*step),1e-7);
        near(p.dTheta,(rail::intersect(alpha,theta+step,c).s-rail::intersect(alpha,theta-step,c).s)/(2*step),1e-7);
        check(rail::positionVariance(p,399.5+866.0254*std::tan(alpha),866.0254,399.5,c)>0,"positive measurement variance");
    }
    reject([&]{rail::intersect(CV_PI/2,0,c);});reject([&]{rail::intersect(CV_PI,0,c);});reject([&]{rail::intersect(NAN,0,c);});
    auto csv=std::filesystem::path(argv[1])/"encoder.csv";
    auto write=[&](const std::string& body){std::ofstream f(csv);f<<"timestamp_ticks,count,homed,direction_valid\n"<<body;};
    write("18000000000000000000,9007199254740993,1,1\n18000000000000001000,9007199254740994,1,1\n18000000000000002000,9007199254740995,0,1\n18000000000000003000,9007199254740996,1,0\n");
    auto config=c;config.zeroCount=9007199254740993LL;config.zeroTheta=.2;config.sign=-1;
    rail::PitchStream stream(csv.string(),config);FrameTime stamp;stamp.hardware=true;stamp.ticks=18000000000000000000ULL;
    auto first=stream.sample(stamp,100000);check(first.valid&&first.count==config.zeroCount,"large exact count");near(first.theta,.2);
    stamp.ticks+=999;stamp.time=stamp.eventRelative=.00999;near(stream.sample(stamp,100000).theta,.2); // future row not used
    stamp.ticks+=1;stamp.time=stamp.eventRelative=.01;near(stream.sample(stamp,100000).theta,.2-c.radiansPerCount());
    stamp.ticks+=1000;stamp.time=stamp.eventRelative=.02;check(stream.sample(stamp,100000).reason=="not_homed","unhomed rejected");
    stamp.ticks+=1000;stamp.time=stamp.eventRelative=.03;check(stream.sample(stamp,100000).reason=="direction_invalid","unknown direction rejected");
    write("18000000000000000000,-500,1,1\n18000000000000001000,-499,1,1\n");
    rail::PitchStream mapped(csv.string(),c);stamp.ticks=18000000000000001000ULL;stamp.eventRelative=.01;stamp.time=.005;
    auto past=mapped.sample(stamp,100000);near(past.theta,-CV_PI/4);near(past.age,.005); // exposure before newer snapshot
    stamp.ticks=18000000000000010000ULL;stamp.time=stamp.eventRelative=.1;check(mapped.sample(stamp,100000).reason=="stale","stale rejected");
    write("1,0,1,1\n1,1,1,1\n");reject([&]{rail::PitchStream bad(csv.string(),c);});
    write("1,0,2,1\n");reject([&]{rail::PitchStream bad(csv.string(),c);});
    write("1,0,1,1,\n");reject([&]{rail::PitchStream bad(csv.string(),c);});
    write("1,9223372036854775808,1,1\n");reject([&]{rail::PitchStream bad(csv.string(),c);});
    rail::Filter filter(c);double t=0;rail::State state;
    for(int i=0;i<90;++i){if(i)t+=(i%3==0?.04:.03);double s=-.07+.04*t+.5*.025*t*t;
        state=filter.step(t,1./30,s,1e-8);check(state.observed,"exact CA observation rejected");
        if(i<5)check(!state.derivativesValid&&!state.predictionValid,"derivative/prediction warmup missing");
    }
    near(state.velocity,.04+.025*t,1e-5);near(state.acceleration,.025,1e-4);
    double next=t+1./30;near(state.nextS,-.07+.04*next+.5*.025*next*next,1e-6);
    auto prediction=filter.step(t+.03,1./30,std::nullopt);check(prediction.valid&&!prediction.observed&&prediction.status=="prediction_only","prediction falsely observed");
    auto outlier=filter.step(t+.06,1./30,10.,1e-8);check(outlier.valid&&!outlier.observed,"innovation outlier accepted");
    auto expiredForecast=filter.step(t+.18,1./30,std::nullopt);check(expiredForecast.valid&&!expiredForecast.predictionValid,"future prediction exceeds expiry");
    auto lost=filter.step(t+.3,1./30,std::nullopt);check(!lost.valid&&lost.status=="lost","prediction never expires");
    auto recovered=filter.step(t+.33,1./30,.01,1e-8);check(recovered.observed&&!recovered.derivativesValid&&recovered.updates==1,"recovery did not reset derivatives");
    reject([&]{filter.step(t+.33,1./30,.01,1e-8);});
    // Feedback qualification is stricter than numerical derivative validity.
    using Source=rail::ObservationSource;
    rail::Filter quality(c);
    constexpr double h=.02;
    for(int i=0;i<8;++i){
        state=quality.step(i*h,h,0.,1e-8,true,Source::Glint);
        check(state.velocityValid==(i>=c.derivativeUpdates-1),"feedback warmup");
    }
    check(state.velocityValid&&state.velocity==0.&&std::string(state.velocityQuality)=="observed","real zero remains valid");
    auto rejected=quality.step(8*h,h,.1,1e-8,true,Source::Glint);
    check(rejected.derivativesValid&&!rejected.velocityValid&&rejected.observationRejected&&
          rejected.consecutiveRejections==1&&std::string(rejected.velocityQuality)=="prediction_only","stale velocity exposed");
    rejected=quality.step(9*h,h,.1,1e-8,true,Source::Glint);
    check(rejected.consecutiveRejections==2&&!rejected.velocityValid,"rejection streak");
    auto fresh=quality.step(10*h,h,0.,1e-8,true,Source::Glint);
    check(fresh.observed&&!fresh.velocityValid&&fresh.consecutiveRejections==0&&
          std::string(fresh.velocityQuality)=="reconfirming","one observation requalified velocity");
    check(quality.step(11*h,h,0.,1e-8,true,Source::Glint).velocityValid,"second fresh sample did not qualify");
    auto switchSource=quality.step(12*h,h,0.,1e-8,true,Source::Outline);
    check(switchSource.observed&&!switchSource.velocityValid,"source transition was trusted too soon");
    check(quality.step(13*h,h,0.,1e-8,true,Source::Outline).velocityValid,"standalone outline cannot qualify");
    auto weak=quality.step(14*h,h,0.,1e-8,false,Source::Outline);
    check(weak.observed&&!weak.velocityValid&&std::string(weak.velocityQuality)=="weak_observation","weak position qualified feedback");
    check(!quality.step(15*h,h,std::nullopt).velocityValid,"missed frame qualified feedback");
    check(!quality.step(16*h,h,0.,1e-8,true,Source::Outline).velocityValid,"miss did not reset qualification");
    check(quality.step(17*h,h,0.,1e-8,true,Source::Outline).velocityValid,"feedback did not recover");
    check(!quality.step(20*h,h,0.,1e-8,true,Source::Outline).velocityValid,"unseen frame gap qualified feedback");
    check(!quality.step(40*h,h,std::nullopt).valid,"expired state remained active");
    // Independent changing-pitch + reversing ball trajectory: quantized signed
    // snapshots feed the same native geometry/filter, with no image truth input.
    {std::ofstream f(csv);f<<"timestamp_ticks,count,homed,direction_valid\n";
        for(int i=0;i<360;++i){double angle=.4*std::sin(.6*i/30.);f<<18000000000000000000ULL+3000*i<<','<<std::llround(angle/c.radiansPerCount())<<",1,1\n";}}
    rail::PitchStream dynamic(csv.string(),c);rail::Filter moving(c);int used=0;double maxError=0;
    for(int i=0;i<360;++i){double time=i/30.,theta=.4*std::sin(.6*time),s=.06*std::sin(.8*time);
        FrameTime frame;frame.hardware=true;frame.ticks=18000000000000000000ULL+3000*i;frame.time=frame.eventRelative=time;
        auto pitch=dynamic.sample(frame,90000);check(pitch.valid,"dynamic count snapshot rejected");
        cv::Vec2d u(std::cos(theta),std::sin(theta)),n(-u[1],u[0]);auto world=c.pivot+s*u+c.normalOffset*n,d=world-c.camera;
        double alpha=std::atan2(d[0],-d[1]);auto position=rail::intersect(alpha,pitch.theta,c);maxError=std::max(maxError,std::abs(position.s-s));
        auto estimate=moving.step(time,1./30,position.s,rail::positionVariance(position,399.5+866.*std::tan(alpha),866.,399.5,c));used+=estimate.observed;
        check(estimate.valid&&std::isfinite(estimate.sigma)&&std::isfinite(estimate.nextSigma),"dynamic state invalid");
    }
    check(maxError<.0002&&used>=350,"dynamic geometry/filter replay failed");
    std::cout<<"PASS: ray geometry/Jacobians, causal uint64 ticks/int64 counts, encoder validity, CA motion, gating and bounded prediction\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
