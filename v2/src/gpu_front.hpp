#pragma once
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudafilters.hpp>
#include <string>
#include <vector>
#include "arc_types.hpp"

struct TemplatePeak { cv::Point2d center;double score=-1; };
struct ArcCandidate {ArcEdge edge;int ray=0;};
struct SphereEdgeAssociation {
    std::vector<ArcEdge> points;
    std::vector<ArcCandidate> candidates;
    cv::Vec3d cameraCenter{0,0,0};
    int candidateCount=0,validHypotheses=0,support=0,alternativeSupport=0;
    double densityRatio=0;
    bool accepted=false,ambiguous=false;
};

class GpuFront {
public:
    explicit GpuFront(const std::string& calibration);
    void process(const cv::Mat& bgr);
    cv::Mat initializationGray();
    cv::Mat previewBgr();
    void setTemplate(cv::Point2d center,double radius);
    void setEdgePolarity(int polarity);
    TemplatePeak match(cv::Point2d predicted,double radius,int missed,double positionSigma=0);
    std::vector<ArcEdge> edges(cv::Point2d predicted,double radius,double searchBand,bool adaptiveContrast=false,bool local=false);
    SphereEdgeAssociation associateSphere(cv::Point2d center,double radius,double band,const cv::Matx33d& k,
        double ballRadius,cv::Vec3d predictedCamera,unsigned seed,bool diagnostics=false);
    bool calibrated() const {return hasCalibration_;}
    bool syntheticCalibration() const {return syntheticCalibration_;}
    cv::Mat processingCameraMatrix() const {return hasCalibration_?newK_.clone():cv::Mat();}
    cv::Size imageSize() const {return gray_.size();}
private:
    cv::cuda::Stream stream_;
    cv::cuda::HostMem staging_{cv::cuda::HostMem::PAGE_LOCKED};
    cv::cuda::GpuMat color_,rawGray_,gray_,mapX_,mapY_,gx_,gy_,pyramid_,template0_,templateScaled_,templateHalf_,response_;
    cv::Ptr<cv::cuda::Filter> sobelX_,sobelY_;
    cv::Ptr<cv::cuda::TemplateMatching> matcher_;
    cv::Mat k_,distortion_,newK_;
    cv::Size calibrationSize_;
    double templateRadius_=0;
    float polarity_=1;
    bool hasCalibration_=false,mapsReady_=false,syntheticCalibration_=false;
};

std::vector<ArcEdge> extractArcEdges(const cv::cuda::GpuMat& gray,
    const cv::cuda::GpuMat& gx,const cv::cuda::GpuMat& gy,
    cv::Point2d center,double radius,double band,float polarity,cv::cuda::Stream& stream,bool adaptiveContrast=false,bool local=false);
