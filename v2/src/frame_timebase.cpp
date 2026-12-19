#include "frame_timebase.hpp"
#include <opencv2/core.hpp>
#include <charconv>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {
std::runtime_error error(const std::string& s){return std::runtime_error("Timing: "+s);}
double number(const cv::FileNode& n,const char* key){
    auto v=n[key];if(v.empty()||(!v.isReal()&&!v.isInt())||!std::isfinite(double(v)))throw error(std::string("require finite numeric ")+key);
    return double(v);
}
std::uint64_t integer(const std::string& s){
    std::uint64_t value=0;auto r=std::from_chars(s.data(),s.data()+s.size(),value);
    if(s.empty()||r.ec!=std::errc()||r.ptr!=s.data()+s.size())throw error("CSV fields must be unsigned decimal uint64 integers");
    return value;
}
}

FrameTimebase::FrameTimebase(const std::string& csv,const std::string& profile,double videoFps){
    if(!(videoFps>0&&videoFps<2000))throw error("invalid video FPS");
    period_=1/videoFps;
    if(csv.empty()!=profile.empty())throw error("--timestamps and --timing-profile must be supplied together");
    if(csv.empty())return;
    hardware_=true;cv::FileStorage f(profile,cv::FileStorage::READ);
    if(!f.isOpened())throw error("cannot open profile");
    if(number(f.root(),"format_version")!=1)throw error("unsupported profile version");
    f["profile_id"]>>profileId_;f["event"]>>event_;f["exposure_mapping_status"]>>status_;
    if(profileId_.empty())throw error("require profile_id");
    if(event_!="vsync_rising"&&event_!="vsync_falling"&&event_!="first_href")throw error("unsupported capture event");
    tickHz_=number(f.root(),"tick_hz");double fps=number(f.root(),"nominal_fps");
    if(tickHz_<1||tickHz_>1e12||std::floor(tickHz_)!=tickHz_||!(fps>=1&&fps<2000))throw error("invalid tick_hz or nominal_fps");
    period_=1/fps;
    auto synthetic=f["synthetic_only"];
    if(!synthetic.isInt()||(int(synthetic)!=0&&int(synthetic)!=1))throw error("require synthetic_only 0 or 1");
    synthetic_=int(synthetic)!=0;
    if(status_=="calibrated"){
        mapped_=true;offset_=number(f.root(),"exposure_start_offset_us")*1e-6;
        exposure_=number(f.root(),"exposure_us")*1e-6;double row=number(f.root(),"reference_raw_row");
        if(exposure_<=0||exposure_>1||std::abs(offset_)>10||row<0||row>100000||std::floor(row)!=row)throw error("invalid exposure mapping");
        referenceRow_=int(row);
    }else if(status_!="unknown")throw error("exposure_mapping_status must be unknown or calibrated");
    // Do not infer exposure mapping from the presence of placeholder numbers.
    std::ifstream input(csv);if(!input)throw error("cannot open timestamp CSV");
    std::string line;if(!std::getline(input,line))throw error("empty timestamp CSV");
    if(!line.empty()&&line.back()=='\r')line.pop_back();
    if(line!="frame_index,frame_id,timestamp_ticks")throw error("CSV header must be frame_index,frame_id,timestamp_ticks");
    while(std::getline(input,line)){
        if(!line.empty()&&line.back()=='\r')line.pop_back();
        auto a=line.find(','),b=a==std::string::npos?a:line.find(',',a+1);
        if(a==std::string::npos||b==std::string::npos||line.find(',',b+1)!=std::string::npos)throw error("invalid timestamp CSV row");
        auto index=integer(line.substr(0,a));Row r{integer(line.substr(a+1,b-a-1)),integer(line.substr(b+1))};
        if(index!=rows_.size())throw error("frame_index must be contiguous from zero");
        if(!rows_.empty()&&(r.frameId<=rows_.back().frameId||r.ticks<=rows_.back().ticks))throw error("frame_id and timestamp_ticks must increase strictly; unwrap counters before replay");
        if(!rows_.empty()&&double(r.ticks-rows_.back().ticks)/tickHz_>1)throw error("timestamp gap exceeds supported 1 second interval");
        rows_.push_back(r);
    }
    if(rows_.empty())throw error("no timestamp rows");
    firstTicks_=rows_.front().ticks;
}

FrameTime FrameTimebase::sample(std::size_t index,double pts){
    if(index!=delivered_)throw error("samples must be requested in order");
    FrameTime out;out.hardware=hardware_;out.exposureMapped=mapped_;out.synthetic=synthetic_;out.horizon=period_;
    if(hardware_){
        if(index>=rows_.size())throw error("timestamp CSV shorter than decoded input");
        const auto& r=rows_[index];out.frameId=r.frameId;out.ticks=r.ticks;
        // Subtract as integers BEFORE converting: uptime counters can exceed 2^53.
        out.eventRelative=double(r.ticks-firstTicks_)/tickHz_;
        out.dt=index?double(r.ticks-rows_[index-1].ticks)/tickHz_:0;
        out.droppedBefore=index?r.frameId-rows_[index-1].frameId-1:0;
        out.time=out.eventRelative+(mapped_?offset_+exposure_/2:0);
        out.source="fpga_ticks";out.reference=mapped_?"reference_row_exposure_midpoint":event_+"_unmapped";
    }else{
        out.frameId=index;out.source="video_pts";out.reference="video_presentation";
        if(!std::isfinite(pts)||pts<0||(index&&pts<=previousEvent_))videoFallback_=true;
        // Once a broken PTS is observed, stay on one monotonic synthetic timeline.
        out.eventRelative=videoFallback_?(index?previousEvent_+period_:0):pts;
        if(videoFallback_)out.source="fps_fallback";
        out.time=out.eventRelative;out.dt=index?out.time-previousTime_:0;
    }
    if(!std::isfinite(out.time)||(index&&(!(out.dt>0)||out.dt>1||out.time<=previousTime_)))throw error("nonmonotonic timestamp or gap exceeds supported 1 second interval");
    previousTime_=out.time;previousEvent_=out.eventRelative;++delivered_;return out;
}

void FrameTimebase::finish(std::size_t frames,bool reachedInputEnd)const{
    if(hardware_&&reachedInputEnd&&frames!=rows_.size())throw error("timestamp CSV longer than decoded input");
}

std::string FrameTimebase::metadataJson()const{
    cv::FileStorage f("",cv::FileStorage::WRITE|cv::FileStorage::MEMORY|cv::FileStorage::FORMAT_JSON);
    f<<"source"<<sourceMode()
     <<"profile_id"<<profileId_<<"event"<<event_<<"tick_hz"<<tickHz_<<"nominal_fps"<<1/period_
     <<"synthetic_only"<<int(synthetic_)<<"exposure_mapping_status"<<status_<<"exposure_time_valid"<<int(mapped_)
     <<"time_origin"<<"first_capture_event; not UTC"<<"prediction_horizon_source"<<(hardware_?"profile_nominal_fps":"video_fps")
     <<"rolling_shutter_corrected"<<0;
    if(mapped_)f<<"exposure_start_offset_us"<<offset_*1e6<<"exposure_us"<<exposure_*1e6<<"reference_raw_row"<<referenceRow_;
    return f.releaseAndGetString();
}
