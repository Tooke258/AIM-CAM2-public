#include "gpu_front.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudawarping.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

GpuFront::GpuFront(const std::string& file){
    if(cv::cuda::getCudaEnabledDeviceCount()<1)throw std::runtime_error("CUDA OpenCV and a CUDA device are required; no CPU fallback");
    cv::cuda::setDevice(0);
    if(!cv::cuda::DeviceInfo(0).isCompatible())throw std::runtime_error("CUDA architecture mismatch");
    if(!file.empty()){
        cv::FileStorage fs(file,cv::FileStorage::READ);if(!fs.isOpened())throw std::runtime_error("Cannot read calibration file");
        fs["camera_matrix"]>>k_;fs["distortion_coefficients"]>>distortion_;fs["rectified_camera_matrix"]>>newK_;
        fs["image_width"]>>calibrationSize_.width;fs["image_height"]>>calibrationSize_.height;
        if(k_.rows!=3||k_.cols!=3||distortion_.empty()||calibrationSize_.area()<=0)throw std::runtime_error("Invalid calibration; require image dimensions, camera_matrix and distortion_coefficients");
        k_.convertTo(k_,CV_64F);distortion_.convertTo(distortion_,CV_64F);
        if(newK_.empty())newK_=k_.clone();else newK_.convertTo(newK_,CV_64F);
        if(!cv::checkRange(k_)||!cv::checkRange(distortion_)||newK_.rows!=3||newK_.cols!=3||!cv::checkRange(newK_)||k_.at<double>(0,0)<=0||k_.at<double>(1,1)<=0)throw std::runtime_error("Invalid camera values");
        std::string model;fs["distortion_model"]>>model;
        if(model!="brown_conrady")throw std::runtime_error("Calibration requires distortion_model: brown_conrady; fisheye is not implemented here");
        int synthetic=0;fs["synthetic_only"]>>synthetic;syntheticCalibration_=synthetic!=0;
        hasCalibration_=true;
    }
    sobelX_=cv::cuda::createSobelFilter(CV_8UC1,CV_32FC1,1,0,3,.125,cv::BORDER_REFLECT101);
    sobelY_=cv::cuda::createSobelFilter(CV_8UC1,CV_32FC1,0,1,3,.125,cv::BORDER_REFLECT101);
    matcher_=cv::cuda::createTemplateMatching(CV_8UC1,cv::TM_CCOEFF_NORMED);
}

void GpuFront::process(const cv::Mat& bgr){
    if(bgr.type()!=CV_8UC3)throw std::runtime_error("Video input must be decoded BGR8");
    if(hasCalibration_&&bgr.size()!=calibrationSize_)throw std::runtime_error("Input size differs from calibration; explicit recalibration/scaling is required");
    if(!gray_.empty()&&bgr.size()!=gray_.size())throw std::runtime_error("Frame size changed during tracking");
    staging_.create(bgr.rows,bgr.cols,bgr.type());bgr.copyTo(staging_.createMatHeader());
    color_.upload(staging_,stream_);cv::cuda::cvtColor(color_,rawGray_,cv::COLOR_BGR2GRAY,0,stream_);
    if(hasCalibration_){
        if(!mapsReady_){cv::Mat mx,my;cv::initUndistortRectifyMap(k_,distortion_,cv::Mat(),newK_,bgr.size(),CV_32FC1,mx,my);mapX_.upload(mx,stream_);mapY_.upload(my,stream_);mapsReady_=true;}
        cv::cuda::remap(rawGray_,gray_,mapX_,mapY_,cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar(),stream_);
    }else gray_=rawGray_;
    sobelX_->apply(gray_,gx_,stream_);sobelY_->apply(gray_,gy_,stream_);
    cv::cuda::pyrDown(gray_,pyramid_,stream_);
    // The decoder owns bgr and the pinned staging buffer is reused next frame.
    stream_.waitForCompletion();
}
cv::Mat GpuFront::initializationGray(){cv::Mat out;gray_.download(out,stream_);stream_.waitForCompletion();return out;}
cv::Mat GpuFront::previewBgr(){
    cv::Mat out;
    if(hasCalibration_){cv::cuda::GpuMat corrected;cv::cuda::remap(color_,corrected,mapX_,mapY_,cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar(),stream_);corrected.download(out,stream_);}
    else color_.download(out,stream_);
    stream_.waitForCompletion();return out;
}
void GpuFront::setTemplate(cv::Point2d c,double r){
    int half=int(std::ceil(r*1.2))+2;cv::Rect rect(cvRound(c.x)-half,cvRound(c.y)-half,2*half+1,2*half+1);
    if((rect&cv::Rect(0,0,gray_.cols,gray_.rows))!=rect)throw std::runtime_error("Initial target too close to border");
    gray_(rect).copyTo(template0_,stream_);templateRadius_=r;
    cv::Mat sample;template0_.download(sample,stream_);stream_.waitForCompletion();
    double inner=0,outer=0;int ni=0,no=0;
    for(int y=0;y<sample.rows;++y)for(int x=0;x<sample.cols;++x){double d=std::hypot(x-half,y-half);if(d<r*.55){inner+=sample.at<uchar>(y,x);ni++;}else if(d>r*1.1){outer+=sample.at<uchar>(y,x);no++;}}
    polarity_=inner/std::max(1,ni)>=outer/std::max(1,no)?1.f:-1.f;
}
void GpuFront::setEdgePolarity(int polarity){
    if(polarity!=1&&polarity!=-1)throw std::runtime_error("Edge polarity must be +1 or -1");
    polarity_=float(polarity);
}
TemplatePeak GpuFront::match(cv::Point2d c,double r,int missed,double positionSigma){
    TemplatePeak out;out.center=c;if(template0_.empty())return out;
    double scale=std::clamp(r/templateRadius_,.6,1.6);int half=std::max(5,cvRound((template0_.cols/2)*scale));
    cv::cuda::resize(template0_,templateScaled_,{2*half+1,2*half+1},0,0,cv::INTER_LINEAR,stream_);
    if(missed>=10){
        cv::cuda::pyrDown(templateScaled_,templateHalf_,stream_);
        matcher_->match(pyramid_,templateHalf_,response_,stream_);stream_.waitForCompletion();
        cv::Point loc;cv::cuda::minMaxLoc(response_,nullptr,&out.score,nullptr,&loc);
        out.center={double(2*loc.x+half),double(2*loc.y+half)};return out;
    }
    // Initial velocity is unknown: use predicted uncertainty to cover a fast first displacement.
    // At steady state this reduces to the original small ROI.
    int pad=std::min(160,int(std::ceil(std::max({24.,r*.8,4*positionSigma})+missed*5)));
    cv::Rect roi(cvRound(c.x)-half-pad,cvRound(c.y)-half-pad,2*(half+pad)+1,2*(half+pad)+1);roi&=cv::Rect(0,0,gray_.cols,gray_.rows);
    if(roi.width<templateScaled_.cols||roi.height<templateScaled_.rows)return out;
    matcher_->match(gray_(roi),templateScaled_,response_,stream_);
    // minMaxLoc returns only compact peak statistics, not the response image.
    stream_.waitForCompletion();cv::Point location;
    cv::cuda::minMaxLoc(response_,nullptr,&out.score,nullptr,&location);
    out.center=cv::Point2d(roi.x+location.x+half,roi.y+location.y+half);return out;
}
std::vector<ArcEdge> GpuFront::edges(cv::Point2d c,double r,double band,bool adaptiveContrast,bool local){return extractArcEdges(gray_,gx_,gy_,c,r,band,polarity_,stream_,adaptiveContrast,local);}
