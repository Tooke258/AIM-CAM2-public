#include "tracking_cpu.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <array>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
int main(){
    try{
        require(aim_tracking_abi_version()==4,"ABI version");
        require(aim_tracking_result_size()==sizeof(AimResult),"circle result layout");
        require(aim_tracking_frame_result_size()==sizeof(AimFrameResult),"frame result layout");
        aim_tracking_set_threads(1);
        cv::Mat storage(260,360,CV_8U,cv::Scalar(220));cv::Mat gray=storage(cv::Rect(0,0,320,260));
        const double cx=158.3,cy=129.7;
        for(int y=0;y<gray.rows;++y)for(int x=0;x<gray.cols;++x){
            double alpha=std::clamp(45.5-std::hypot(x-cx,y-cy),0.,1.);
            gray.at<unsigned char>(y,x)=cv::saturate_cast<unsigned char>(220*(1-alpha)+72*alpha);
        }
        cv::Mat before=storage.clone();std::array<float,128> ct{},st{};
        for(int i=0;i<128;++i){float theta=float(i)*float(2*CV_PI/128);ct[i]=std::cos(theta);st[i]=std::sin(theta);}
        AimReference ref{};ref.valid=1;ref.interval_count=-1;ref.top[2]=80;ref.bottom[2]=180;ref.x_coverage[1]=320;
        AimScale scale{};scale.median[0]=scale.median[1]=.9;scale.bounds[0]=scale.bounds[2]=.88;scale.bounds[1]=scale.bounds[3]=.92;scale.x_coverage[0]=80;scale.x_coverage[1]=260;
        AimFrameResult result{};
        int code=aim_tracking_frame(gray.data,gray.cols,gray.rows,int(gray.step),cx,cy,&ref,&scale,ct.data(),st.data(),&result);
        require(code==1&&result.family==1,"supported circle");
        require(std::hypot(result.x-cx,result.y-cy)<.8,"synthetic center");
        require(result.circle_attempts==25,"multi-seed scheduling");
        require(cv::norm(storage,before,cv::NORM_INF)==0,"readonly strided input");
        gray.setTo(220);
        code=aim_tracking_frame(gray.data,gray.cols,gray.rows,int(gray.step),cx,cy,&ref,&scale,ct.data(),st.data(),&result);
        require(code==4,"empty frame must not retain previous center");
        require(result.ellipse_attempts==25,"ellipse fallback exercised");
        ref.valid=0;
        require(aim_tracking_frame(gray.data,gray.cols,gray.rows,int(gray.step),cx,cy,&ref,&scale,ct.data(),st.data(),&result)==2,"missing reference");
        require(aim_tracking_frame(nullptr,320,260,320,cx,cy,&ref,&scale,ct.data(),st.data(),&result)<0,"invalid input");
        ref.valid=1;scale.median[0]=std::numeric_limits<double>::quiet_NaN();
        require(aim_tracking_frame(gray.data,gray.cols,gray.rows,int(gray.step),cx,cy,&ref,&scale,ct.data(),st.data(),&result)<0,"invalid native model");
        std::cout<<"native CPU ABI, known geometry, gates, readonly ROI and missing-frame checks passed\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
