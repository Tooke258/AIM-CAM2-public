#pragma once
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

struct FrameTime {
    std::uint64_t frameId=0,ticks=0,droppedBefore=0;
    double time=0,eventRelative=0,dt=0,horizon=0;
    std::string source,reference;
    bool hardware=false,exposureMapped=false,synthetic=false;
};

// Capture-relative time only. GPU/decoder execution time never enters the motion model.
class FrameTimebase {
public:
    FrameTimebase(const std::string& csv,const std::string& profile,double videoFps);
    FrameTime sample(std::size_t index,double videoPtsSeconds);
    void finish(std::size_t frames,bool reachedInputEnd) const;
    std::string metadataJson() const;
    std::string sourceMode() const {return hardware_?"fpga_ticks":videoFallback_?"fps_fallback":"video_pts";}
    int referenceRawRow() const {return referenceRow_;}
    double tickHz() const {return tickHz_;}
private:
    struct Row {std::uint64_t frameId,ticks;};
    std::vector<Row> rows_;
    double tickHz_=0,period_=0,offset_=0,exposure_=std::numeric_limits<double>::quiet_NaN();
    double previousTime_=0,previousEvent_=0;
    std::uint64_t firstTicks_=0;
    std::size_t delivered_=0;
    int referenceRow_=-1;
    bool hardware_=false,mapped_=false,synthetic_=false,videoFallback_=false;
    std::string event_="video_pts",status_="unavailable",profileId_;
};
