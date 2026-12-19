#include "bearing_track.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace rail {
namespace {
std::runtime_error error(const std::string& text){return std::runtime_error("Rail: "+text);}
double numeric(const cv::FileNode& node,const char* key){auto n=node[key];if(n.empty()||(!n.isInt()&&!n.isReal())||!std::isfinite(double(n)))throw error(std::string("finite number required: ")+key);return double(n);}
int integral(const cv::FileNode& node,const char* key){double n=numeric(node,key);if(n!=std::floor(n)||std::abs(n)>1000000)throw error(std::string("integer required: ")+key);return int(n);}
template<class T>T integer(const std::string& text){T value{};auto result=std::from_chars(text.data(),text.data()+text.size(),value);if(text.empty()||result.ec!=std::errc()||result.ptr!=text.data()+text.size())throw error("invalid integer in count/timestamp");return value;}
double cross(cv::Vec2d a,cv::Vec2d b){return a[0]*b[1]-a[1]*b[0];}
cv::Vec2d vec(const cv::FileNode& root,const char* key){auto node=root[key];if(!node.isSeq()||node.size()!=2)throw error(std::string("2D vector required: ")+key);cv::Vec2d out;for(int i=0;i<2;++i){out[i]=double(node[i]);if(!std::isfinite(out[i]))throw error("invalid vector");}return out;}
std::int64_t subtract(std::int64_t count,std::int64_t zero){
    if((zero>0&&count<std::numeric_limits<std::int64_t>::min()+zero)||(zero<0&&count>std::numeric_limits<std::int64_t>::max()+zero))throw error("count minus zero overflow");
    return count-zero;
}
double difference(std::uint64_t a,std::uint64_t b,double hz){return a>=b?double(a-b)/hz:-double(b-a)/hz;}
cv::Matx33d transition(double dt){return {1,dt,.5*dt*dt,0,1,dt,0,0,1};}
}

Config Config::read(const std::string& path){
    cv::FileStorage file(path,cv::FileStorage::READ);if(!file.isOpened())throw error("cannot read track rig");auto root=file.root();
    std::string axis;file["motion_image_axis"]>>axis;if(axis!="x")throw error("current native track mode requires top-down camera and image-x motion plane");
    if(integral(root,"format_version")!=1)throw error("unsupported track rig version");
    Config c;c.camera=vec(root,"camera_m");c.pivot=vec(root,"pivot_m");c.normalOffset=numeric(root,"normal_offset_m");
    c.sMin=numeric(root,"s_min_m");c.sMax=numeric(root,"s_max_m");c.minCross=numeric(root,"min_ray_track_cross");
    c.maxPairX=numeric(root,"max_pair_along_difference_px");c.maxReprojection=numeric(root,"max_reprojection_rms_px");
    c.pixelSigma=numeric(root,"pixel_sigma_px");c.thetaExtraSigma=numeric(root,"theta_extra_sigma_rad");int synthetic=integral(root,"synthetic_only");if(synthetic!=0&&synthetic!=1)throw error("synthetic_only must be 0 or 1");c.synthetic=synthetic==1;
    auto enc=root["encoder"];c.pulsesPerRevolution=integral(enc,"pulses_per_revolution");c.decodeMultiplier=integral(enc,"decode_multiplier");
    c.ratio=numeric(enc,"encoder_revolutions_per_rail_revolution");c.sign=integral(enc,"positive_count_sign");c.zeroTheta=numeric(enc,"zero_angle_rad");
    std::string zero;enc["zero_count"]>>zero;c.zeroCount=integer<std::int64_t>(zero);
    c.maxEncoderAge=numeric(enc,"max_sample_age_s");c.minTheta=numeric(enc,"min_angle_rad");c.maxTheta=numeric(enc,"max_angle_rad");
    if(!enc["reference_mode"].empty())enc["reference_mode"]>>c.referenceMode;
    if(c.referenceMode!="configured_zero"&&c.referenceMode!="z_index")throw error("reference_mode must be configured_zero or z_index");
    if(c.referenceMode=="z_index"){
        c.indexDirection=integral(enc,"index_count_direction");c.indexToleranceCounts=integral(enc,"index_tolerance_counts");
        if(c.ratio!=1.||c.maxTheta-c.minTheta>=2*CV_PI||c.zeroTheta<c.minTheta||c.zeroTheta>c.maxTheta||
           (c.indexDirection!=1&&c.indexDirection!=-1)||c.indexToleranceCounts<0||c.indexToleranceCounts>=c.pulsesPerRevolution*c.decodeMultiplier/2)
            throw error("z_index requires 1:1, less than one revolution of rail travel, valid reference angle/direction/tolerance");
    }
    auto k=root["filter"];c.jerkDensity=numeric(k,"jerk_spectral_density_m2_s5");c.innovationGate=numeric(k,"innovation_gate_squared");
    c.initialVelocitySigma=numeric(k,"initial_velocity_sigma_m_s");c.initialAccelerationSigma=numeric(k,"initial_acceleration_sigma_m_s2");
    c.maxPredictionGap=numeric(k,"max_prediction_gap_s");c.directionDeadband=numeric(k,"direction_deadband_m_s");c.derivativeUpdates=integral(k,"min_derivative_updates");
    if(!(c.sMax>c.sMin&&c.minCross>0&&c.minCross<=1&&c.maxPairX>0&&c.maxReprojection>0&&c.pixelSigma>0&&c.thetaExtraSigma>=0&&
        c.pulsesPerRevolution>0&&(c.decodeMultiplier==1||c.decodeMultiplier==2||c.decodeMultiplier==4)&&c.ratio>0&&(c.sign==1||c.sign==-1)&&
        c.maxEncoderAge>=0&&c.maxEncoderAge<=1&&c.maxTheta>c.minTheta&&c.jerkDensity>0&&c.innovationGate>0&&c.initialVelocitySigma>0&&c.initialAccelerationSigma>0&&
        c.maxPredictionGap>0&&c.maxPredictionGap<=1&&c.derivativeUpdates>=3&&c.directionDeadband>=0))throw error("invalid geometry, encoder or filter limits");
    return c;
}
double Config::radiansPerCount()const{return 2*CV_PI/(double(pulsesPerRevolution)*decodeMultiplier*ratio);}

Position intersect(double alpha,double theta,const Config& c){
    if(!std::isfinite(alpha)||!std::isfinite(theta))throw error("finite angles required");
    cv::Vec2d u(std::cos(theta),std::sin(theta)),n(-std::sin(theta),std::cos(theta)),ray(std::sin(alpha),-std::cos(alpha));
    auto origin=c.pivot+c.normalOffset*n;double denominator=cross(u,ray),numerator=cross(c.camera-origin,ray);
    if(std::abs(denominator)<c.minCross)throw error("ill-conditioned ray/track intersection");
    Position out;out.s=numerator/denominator;out.world=origin+out.s*u;out.range=(out.world-c.camera).dot(ray);
    if(out.range<=0||out.s<c.sMin||out.s>c.sMax)throw error("intersection behind camera or outside rail limits");
    cv::Vec2d dr(std::cos(alpha),std::sin(alpha));out.dAlpha=(cross(c.camera-origin,dr)*denominator-numerator*cross(u,dr))/(denominator*denominator);
    out.dTheta=c.normalOffset-out.s*cross(n,ray)/denominator;out.condition=1/std::abs(denominator);return out;
}
double positionVariance(const Position& p,double pixelX,double focal,double principal,const Config& c){
    double coordinate=(pixelX-principal)/focal,dAlpha=1/(focal*(1+coordinate*coordinate));
    double thetaVariance=c.radiansPerCount()*c.radiansPerCount()/12+c.thetaExtraSigma*c.thetaExtraSigma;
    return std::max(1e-14,p.dAlpha*p.dAlpha*dAlpha*dAlpha*c.pixelSigma*c.pixelSigma/2+p.dTheta*p.dTheta*thetaVariance);
}

PitchStream::PitchStream(const std::string& path,const Config& config,const std::string& indexPath):config_(config){
    if((config_.referenceMode=="z_index")!=!indexPath.empty())throw error("z_index mode requires --encoder-index; configured_zero mode does not accept it");
    referenced_=config_.referenceMode=="configured_zero";referenceCount_=config_.zeroCount;
    std::ifstream file(path);if(!file)throw error("cannot read encoder CSV");std::string line;
    if(!std::getline(file,line))throw error("empty encoder CSV");if(!line.empty()&&line.back()=='\r')line.pop_back();
    if(line!="timestamp_ticks,count,homed,direction_valid")throw error("encoder header must be timestamp_ticks,count,homed,direction_valid");
    while(std::getline(file,line)){
        if(!line.empty()&&line.back()=='\r')line.pop_back();std::stringstream stream(line);std::string part;std::vector<std::string> fields;
        while(std::getline(stream,part,','))fields.push_back(part);
        if(fields.size()!=4||line.back()==',')throw error("invalid encoder row");
        auto ticks=integer<std::uint64_t>(fields[0]);auto count=integer<std::int64_t>(fields[1]);int homed=integer<int>(fields[2]),direction=integer<int>(fields[3]);
        if((homed!=0&&homed!=1)||(direction!=0&&direction!=1))throw error("homed/direction_valid must be 0 or 1");
        if(!rows_.empty()&&ticks<=rows_.back().ticks)throw error("encoder timestamps must increase strictly");rows_.push_back({ticks,count,homed!=0,direction!=0});
    }
    if(rows_.empty())throw error("no encoder snapshots");
    if(!indexPath.empty()){
        std::ifstream events(indexPath);if(!events)throw error("cannot read index events");
        if(!std::getline(events,line))throw error("empty index file");if(!line.empty()&&line.back()=='\r')line.pop_back();
        if(line!="timestamp_ticks,count,direction,valid")throw error("index header must be timestamp_ticks,count,direction,valid");
        while(std::getline(events,line)){
            if(!line.empty()&&line.back()=='\r')line.pop_back();std::stringstream stream(line);std::string part;std::vector<std::string> fields;
            while(std::getline(stream,part,','))fields.push_back(part);
            if(fields.size()!=4||line.back()==',')throw error("invalid index row");
            auto ticks=integer<std::uint64_t>(fields[0]);auto count=integer<std::int64_t>(fields[1]);int direction=integer<int>(fields[2]),valid=integer<int>(fields[3]);
            if((direction!=1&&direction!=-1)||(valid!=0&&valid!=1))throw error("index requires signed direction and boolean valid");
            if(!indices_.empty()&&ticks<=indices_.back().ticks)throw error("index timestamps must increase strictly");indices_.push_back({ticks,count,direction,valid!=0});
        }
        // A header-only index file means no index has been acquired, not an
        // error or a license to fall back to the configured placeholder zero.
    }
}
Pitch PitchStream::sample(const FrameTime& stamp,double tickHz){
    if(!stamp.hardware||!(tickHz>0))throw error("encoder requires shared FPGA timestamps");
    double offset=stamp.time-stamp.eventRelative;
    auto age=[&](const Row& row){return difference(stamp.ticks,row.ticks,tickHz)+offset;};
    while(nextIndex_<indices_.size()&&difference(stamp.ticks,indices_[nextIndex_].ticks,tickHz)+offset>=-1e-12){
        auto event=indices_[nextIndex_++];if(!event.valid||event.direction!=config_.indexDirection)continue;
        if(!referenced_){referenceCount_=event.count;referenced_=true;}
        else{
            // Keep the original continuous origin. A later index never causes
            // a hidden reset/jump; a mismatch latches a fault until restart.
            auto delta=subtract(event.count,referenceCount_);auto period=std::int64_t(config_.pulsesPerRevolution)*config_.decodeMultiplier;
            auto remainder=delta%period;if(remainder<0)remainder+=period;
            if(std::min(remainder,period-remainder)>config_.indexToleranceCounts)indexFault_=true;
        }
    }
    while(next_<rows_.size()&&age(rows_[next_])>=-1e-12)++next_;
    Pitch out;out.referenceValid=referenced_&&!indexFault_;out.referenceCount=referenceCount_;
    if(next_){out.count=rows_[next_-1].count;out.age=std::max(0.,age(rows_[next_-1]));}
    if(indexFault_){out.reason="index_mismatch";return out;}
    if(!referenced_){out.reason="waiting_for_index";return out;}
    if(!next_)return out;auto row=rows_[next_-1];
    if(!row.homed){out.reason="not_homed";return out;}if(!row.direction){out.reason="direction_invalid";return out;}
    if(out.age>config_.maxEncoderAge+1e-12){out.reason="stale";return out;}
    auto delta=subtract(row.count,referenceCount_);
    if(std::abs(double(delta))>9e15)throw error("count displacement too large for exact conversion");
    out.theta=config_.zeroTheta+config_.sign*double(delta)*config_.radiansPerCount();
    if(out.theta<config_.minTheta||out.theta>config_.maxTheta){out.reason="angle_out_of_range";return out;}
    out.valid=true;out.reason="valid";return out;
}

State Filter::step(double time,double horizon,std::optional<double> observation,double variance,bool trusted,ObservationSource source){
    if(!std::isfinite(time)||!std::isfinite(horizon)||horizon<0||horizon>1||(haveTime_&&time<=previousTime_))throw error("invalid filter time/horizon");
    if(observation&&(!std::isfinite(*observation)||!std::isfinite(variance)||variance<=0))throw error("invalid observation variance");
    double dt=haveTime_?time-previousTime_:0;previousTime_=time;haveTime_=true;
    if(active_&&time-lastTrusted_>config_.maxPredictionGap)active_=false;
    const double maxConsecutiveGap=horizon>0?1.5*horizon:config_.maxPredictionGap;
    const bool continuing=active_&&velocitySupport_>0&&source==velocitySource_&&
        time-lastTrusted_<=maxConsecutiveGap+1e-12;
    bool used=false,rejected=false;
    if(!active_&&observation&&trusted){x_={*observation,0,0};p_=cv::Matx33d::diag({variance,config_.initialVelocitySigma*config_.initialVelocitySigma,config_.initialAccelerationSigma*config_.initialAccelerationSigma});
        active_=true;lastObservation_=lastTrusted_=time;updates_=1;used=true;}
    else if(active_){
        auto f=transition(dt);double d2=dt*dt,d3=d2*dt,d4=d3*dt,d5=d4*dt;
        cv::Matx33d q(d5/20,d4/8,d3/6,d4/8,d3/3,d2/2,d3/6,d2/2,dt);x_=f*x_;p_=f*p_*f.t()+config_.jerkDensity*q;
        if(observation){double residual=*observation-x_[0],innovation=p_(0,0)+variance;
            if(residual*residual/innovation<=config_.innovationGate){
                cv::Vec3d gain(p_(0,0)/innovation,p_(1,0)/innovation,p_(2,0)/innovation);x_+=gain*residual;
                auto a=cv::Matx33d::eye();for(int i=0;i<3;++i)a(i,0)-=gain[i];
                p_=a*p_*a.t()+variance*(gain*gain.t());p_=(p_+p_.t())*.5;
                if(trusted){++updates_;lastTrusted_=time;}lastObservation_=time;used=true;
            }else rejected=true;
        }
    }
    if(used&&trusted){
        velocitySupport_=continuing?2:1;
        velocitySource_=source;
    }else velocitySupport_=0;
    rejections_=rejected?rejections_+1:0;
    State out;
    out.observationRejected=rejected;out.consecutiveRejections=rejections_;
    if(!active_)return out;
    out.valid=true;out.observed=used;out.updates=updates_;out.derivativesValid=updates_>=config_.derivativeUpdates;
    out.velocityValid=out.derivativesValid&&velocitySupport_>=2;
    out.velocityQuality=!used?"prediction_only":!trusted?"weak_observation":!out.derivativesValid?"warming_up":
        out.velocityValid?"observed":"reconfirming";
    out.status=!used?"prediction_only":out.derivativesValid?"tracking":"warming_up";out.s=x_[0];out.velocity=x_[1];out.acceleration=x_[2];
    out.observationAge=time-lastObservation_;out.sigma=std::sqrt(std::max(0.,p_(0,0)));
    out.velocitySigma=std::sqrt(std::max(0.,p_(1,1)));out.accelerationSigma=std::sqrt(std::max(0.,p_(2,2)));
    out.predictionValid=out.derivativesValid&&time-lastTrusted_+horizon<=config_.maxPredictionGap+1e-12;
    cv::Vec3d h(1,horizon,.5*horizon*horizon);out.nextS=h.dot(x_);
    out.nextSigma=std::sqrt(std::max(0.,h.dot(p_*h)+config_.jerkDensity*std::pow(horizon,5)/20));return out;
}
}
