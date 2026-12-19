#pragma once
#include "frame_timebase.hpp"
#include <opencv2/core.hpp>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace rail {
struct Config {
    cv::Vec2d camera{},pivot{};
    double normalOffset=0,sMin=0,sMax=0,minCross=.1,maxPairX=1.,maxReprojection=1.;
    double pixelSigma=.1,thetaExtraSigma=0,jerkDensity=1.,innovationGate=25.;
    double initialVelocitySigma=.5,initialAccelerationSigma=2.,maxPredictionGap=.2,directionDeadband=.002;
    int derivativeUpdates=6,pulsesPerRevolution=1000,decodeMultiplier=4,sign=1;
    double ratio=1.,zeroTheta=0,maxEncoderAge=.02,minTheta=-1.4,maxTheta=1.4;
    std::int64_t zeroCount=0;
    std::string referenceMode="configured_zero";
    int indexDirection=1,indexToleranceCounts=2;
    bool synthetic=false;
    static Config read(const std::string& path);
    double radiansPerCount() const;
};
struct Position {double s=0,range=0,dAlpha=0,dTheta=0,condition=0;cv::Vec2d world{};};
Position intersect(double alpha,double theta,const Config& config);
double positionVariance(const Position& position,double pixelX,double focal,double principal,const Config& config);
struct Pitch {
    bool valid=false;double theta=0,age=0;std::int64_t count=0;std::string reason="no_sample";
    bool referenceValid=false;std::int64_t referenceCount=0;
};
// Rows are snapshots of an already decoded, unwrapped signed FPGA count.
// Both streams share the same tick domain. Only samples at/before the frame
// reference time are used; no future encoder row or video truth is consulted.
class PitchStream {
public:
    PitchStream(const std::string& path,const Config& config,const std::string& indexPath="");
    Pitch sample(const FrameTime& stamp,double tickHz);
private:
    struct Row {std::uint64_t ticks;std::int64_t count;bool homed,direction;};
    Config config_;std::vector<Row> rows_;std::size_t next_=0;
    struct Index {std::uint64_t ticks;std::int64_t count;int direction;bool valid;};
    std::vector<Index> indices_;std::size_t nextIndex_=0;
    bool referenced_=false,indexFault_=false;std::int64_t referenceCount_=0;
};
enum class ObservationSource { Unknown, Glint, Outline };
struct State {
    bool valid=false,observed=false,derivativesValid=false,predictionValid=false;int updates=0;std::string status="lost";
    // Velocity can be numerically available while unsuitable as feedback.
    bool velocityValid=false,observationRejected=false;
    int consecutiveRejections=0;
    const char* velocityQuality="lost";
    double s=0,velocity=0,acceleration=0,nextS=0,sigma=0,nextSigma=0,velocitySigma=0,accelerationSigma=0,observationAge=0;
};
class Filter {
public:
    explicit Filter(const Config& config):config_(config){}
    State step(double time,double horizon,std::optional<double> observation,double variance=0,bool trusted=true,
               ObservationSource source=ObservationSource::Unknown);
private:
    Config config_;bool active_=false,haveTime_=false;double previousTime_=0,lastObservation_=0,lastTrusted_=0;int updates_=0;
    int velocitySupport_=0,rejections_=0;
    ObservationSource velocitySource_=ObservationSource::Unknown;
    cv::Vec3d x_{};cv::Matx33d p_{};
};
}
