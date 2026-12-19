#pragma once
#include "glint_geometry.hpp"
#include "bearing_track.hpp"

namespace outline {
struct Observation {
    double s=0,variance=0,support=0,pixelsPerMetre=0;
};
// Optional diagnostics for offline score/acceptance studies.
struct ScoreSample {double s=0,score=0,support=0;bool perimeterValid=false;};
struct Diagnostics {
    bool captureCurve=false;
    const char* status="geometry";
    double diameterPx=0;
    std::vector<ScoreSample> curve;
};
// Both search modes accept an 8-bit grayscale plane or an 8-bit BGR image.
// Local silhouette continuation around the current metric prediction.
std::optional<Observation> observe(const cv::Mat& frame,const glint::Rig& rig,const rail::Config& track,
                                   double theta,double predictedS,Diagnostics* diagnostic=nullptr);
// Search the visible, calibrated rail for one full silhouette without a seed.
std::optional<Observation> acquire(const cv::Mat& frame,const glint::Rig& rig,const rail::Config& track,double theta,Diagnostics* diagnostic=nullptr);
}
