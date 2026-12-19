#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc,char** argv)try{
    if(argc!=4)throw std::runtime_error("distort_fixture INPUT OUTPUT_AVI CALIBRATION_YAML");
    cv::VideoCapture cap(argv[1],cv::CAP_FFMPEG);
    if(!cap.isOpened())throw std::runtime_error("Cannot open fixture");
    cv::Mat frame;cap>>frame;if(frame.empty())throw std::runtime_error("Empty fixture");
    cv::Mat k=(cv::Mat_<double>(3,3)<<650,0,400,0,645,300,0,0,1);
    cv::Mat d=(cv::Mat_<double>(1,5)<<-.3,.08,.001,-.002,0);
    cv::FileStorage file(argv[3],cv::FileStorage::WRITE);
    if(!file.isOpened())throw std::runtime_error("Cannot write calibration fixture");
    file<<"synthetic_only"<<1<<"distortion_model"<<"brown_conrady"<<"image_width"<<frame.cols<<"image_height"<<frame.rows
        <<"camera_matrix"<<k<<"rectified_camera_matrix"<<k<<"distortion_coefficients"<<d;file.release();
    std::vector<cv::Point2f> raw,ideal;raw.reserve(frame.total());
    for(int y=0;y<frame.rows;++y)for(int x=0;x<frame.cols;++x)raw.push_back({float(x),float(y)});
    cv::undistortPoints(raw,ideal,k,d,cv::noArray(),k,cv::TermCriteria(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,30,1e-10));
    cv::Mat mx(frame.size(),CV_32F),my(frame.size(),CV_32F);
    for(int y=0;y<frame.rows;++y)for(int x=0;x<frame.cols;++x){
        auto p=ideal[size_t(y)*frame.cols+x];mx.at<float>(y,x)=p.x;my.at<float>(y,x)=p.y;
    }
    cv::VideoWriter out(argv[2],cv::VideoWriter::fourcc('M','J','P','G'),cap.get(cv::CAP_PROP_FPS),frame.size());
    if(!out.isOpened())throw std::runtime_error("Cannot write fixture");
    int n=0;do{cv::Mat distorted;cv::remap(frame,distorted,mx,my,cv::INTER_LINEAR,cv::BORDER_CONSTANT);out.write(distorted);++n;}while(cap.read(frame));
    std::cout<<"Distorted synthetic frames: "<<n<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
