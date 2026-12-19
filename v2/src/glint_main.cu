#include "glint_geometry.hpp"
#include "frame_timebase.hpp"
#include "bearing_track.hpp"
#include "rail_outline.hpp"
#include <opencv2/core/cuda.hpp>
#include <opencv2/videoio.hpp>
#include <cuda_runtime.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <limits>
#include <sstream>
#include <string_view>
#include <vector>

namespace {
constexpr int MaxPixels=8192,Keep=8,MaxRecoveryTiles=128;
struct Blob {double x=0,y=0,distance=0,saturated=0;int area=0;};
struct Candidates {Blob values[Keep];int count=0;};
struct Search {double x,y;int halfwidth;};
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count){check(cudaMalloc(&data_,count*sizeof(T)));}
    ~DeviceBuffer(){cudaFree(data_);}
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    T* get() const{return data_;}
private:
    T* data_=nullptr;
};
// One CUDA block per ROI. Ordinary tracking runs two blocks; recovery batches
// the small windows along the projected rail in one launch.
__global__ void extract(const uchar3* image,size_t pitch,int width,int height,Search s0,Search s1,Candidates* output,bool green,const Search* searches=nullptr){
    __shared__ unsigned char gray[MaxPixels];
    __shared__ unsigned short labels[MaxPixels],nextLabels[MaxPixels];
    __shared__ int histogram[256],changed;
    __shared__ float background,threshold;
    Search search=searches?searches[blockIdx.x]:(blockIdx.x?s1:s0);int tid=threadIdx.x;
    int x0=max(0,int(floor(search.x+.5))-search.halfwidth),x1=min(width,int(floor(search.x+.5))+search.halfwidth+1);
    int y0=max(0,int(floor(search.y+.5))-search.halfwidth),y1=min(height,int(floor(search.y+.5))+search.halfwidth+1);
    int w=x1-x0,h=y1-y0,n=w*h;
    if(tid==0)output[blockIdx.x].count=0;
    if(w<5||h<5||n>MaxPixels)return;
    histogram[tid]=0;__syncthreads();
    for(int i=tid;i<n;i+=blockDim.x){auto row=reinterpret_cast<const uchar3*>(reinterpret_cast<const char*>(image)+size_t(y0+i/w)*pitch);
        auto p=row[x0+i%w];unsigned char value=green?max(0,int(p.y)-max(int(p.x),int(p.z))):
            (1868*int(p.x)+9617*int(p.y)+4899*int(p.z)+8192)>>14;gray[i]=value;atomicAdd(&histogram[value],1);}
    __syncthreads();
    if(tid==0){double rank=(n-1)*.25;int lower=int(floor(rank)),upper=int(ceil(rank)),sum=0,lowValue=0,highValue=0,peak=0;
        for(int value=0;value<256;++value){int before=sum;sum+=histogram[value];if(lower>=before&&lower<sum)lowValue=value;if(upper>=before&&upper<sum)highValue=value;if(histogram[value])peak=value;}
        background=float(lowValue+(highValue-lowValue)*(rank-lower));threshold=green?(peak-background<16||peak<24?256:fmaxf(24.f,background+.6f*(peak-background))):
            (peak-background<30||peak<100?256:background+.6f*(peak-background));}
    __syncthreads();
    for(int i=tid;i<n;i+=blockDim.x)labels[i]=gray[i]>=threshold?i+1:0;
    __syncthreads();
    // Monotone 8-connected label propagation. n is a hard convergence bound;
    // normal compact bright spots converge in a few iterations.
    for(int iteration=0;iteration<n;++iteration){
        if(tid==0)changed=0;__syncthreads();
        for(int i=tid;i<n;i+=blockDim.x){unsigned short label=labels[i];
            if(label){int x=i%w,y=i/w;for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){
                if(x+dx<0||x+dx>=w||y+dy<0||y+dy>=h)continue;auto other=labels[i+dy*w+dx];if(other&&other<label)label=other;}}
            nextLabels[i]=label;if(label!=labels[i])atomicExch(&changed,1);}
        __syncthreads();for(int i=tid;i<n;i+=blockDim.x)labels[i]=nextLabels[i];__syncthreads();if(!changed)break;
    }
    if(tid==0){Candidates result{};
        for(int root=0;root<n;++root){if(labels[root]!=root+1)continue;
            int area=0,left=w,right=0,top=h,bottom=0,saturated=0;double total=0,mx=0,my=0;
            for(int i=0;i<n;++i)if(labels[i]==root+1){int x=i%w,y=i/w;++area;left=min(left,x);right=max(right,x);top=min(top,y);bottom=max(bottom,y);if(green){auto row=reinterpret_cast<const uchar3*>(reinterpret_cast<const char*>(image)+size_t(y0+y)*pitch);
                    saturated+=row[x0+x].y>=250;}else saturated+=gray[i]>=250;
                double weight=fmax(0.,double(gray[i])-background);total+=weight;mx+=x*weight;my+=y*weight;}
            if(area<2||area>45||max(right-left+1,bottom-top+1)>10||total<=0)continue;
            if(searches&&(left==0||right==w-1||top==0||bottom==h-1))continue;
            Blob blob;blob.x=x0+mx/total;blob.y=y0+my/total;blob.area=area;blob.saturated=double(saturated)/area;
            blob.distance=hypot(blob.x-search.x,blob.y-search.y);if(blob.distance>search.halfwidth)continue;
            int index=result.count;if(index<Keep)++result.count;else{index=Keep-1;if(blob.distance>=result.values[index].distance)continue;}
            result.values[index]=blob;while(index>0&&result.values[index].distance<result.values[index-1].distance){auto temp=result.values[index-1];result.values[index-1]=result.values[index];result.values[index]=temp;--index;}
        }
        output[blockIdx.x]=result;
    }
}
glint::Rig readRig(const std::string& path){
    cv::FileStorage file(path,cv::FileStorage::READ);if(!file.isOpened())throw std::runtime_error("Cannot open rig");glint::Rig r;
    r.radius=double(file["radius"]);r.width=int(file["width"]);r.height=int(file["height"]);
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)r.k(i,j)=double(file["k"][i][j]);
    for(int i=0;i<2;++i){for(int j=0;j<3;++j)r.lights[i][j]=double(file["lights"][i][j]);r.seed[i]={double(file["seed"][i][0]),double(file["seed"][i][1])};}
    if(!file["distortion"].empty())for(auto value:file["distortion"])r.distortion.push_back(double(value));
    if(!r.distortion.empty()&&r.distortion.size()!=4&&r.distortion.size()!=5&&r.distortion.size()!=8)throw std::runtime_error("Distortion requires 4, 5 or 8 Brown coefficients");
    if(!(r.radius>0&&r.k(0,0)>0&&r.k(1,1)>0&&r.width>0&&r.height>0&&cv::norm(r.lights[0]-r.lights[1])>1e-6))throw std::runtime_error("Invalid rig parameters");
    for(auto p:r.seed)if(!std::isfinite(p.x)||!std::isfinite(p.y))throw std::runtime_error("Invalid seed");return r;
}
struct PairObservation {
    glint::Fit fit;
    std::optional<rail::Position> position;
    double variance=0;
};
PairObservation verifyRail(const glint::Pair& raw,const glint::Rig& rig,const rail::Config& track,const rail::Pitch& pitch){
    PairObservation out;
    try{
        auto points=glint::rectify(raw,rig);
        if(std::abs(points[0].x-points[1].x)>track.maxPairX||
           std::abs((points[0].y+points[1].y)*.5-rig.k(1,2))>track.maxPairX)return out;
        if(!pitch.valid){out.fit.accepted=true;return out;} // image only during homing
        double x=(points[0].x+points[1].x)*.5,alpha=std::atan((x-rig.k(0,2))/rig.k(0,0));
        auto position=rail::intersect(alpha,pitch.theta,track);
        out.fit.center={position.world[0]-track.camera[0],0,track.camera[1]-position.world[1]};
        auto expected=glint::forward(out.fit.center,rig);
        auto residual=expected-cv::Vec4d(points[0].x,points[0].y,points[1].x,points[1].y);
        out.fit.rms=std::sqrt(residual.dot(residual)/4);
        out.fit.depthSigma=std::numeric_limits<double>::quiet_NaN();
        out.fit.accepted=out.fit.rms<=track.maxReprojection;
        if(out.fit.accepted){out.position=position;out.variance=rail::positionVariance(position,x,rig.k(0,0),rig.k(0,2),track);}
    }catch(const std::exception&){}
    return out;
}
double pairDistance(const glint::Pair& a,const glint::Pair& b){
    return std::max(cv::norm(a[0]-b[0]),cv::norm(a[1]-b[1]));
}
std::vector<Search> recoveryWindows(const glint::Rig& rig,const rail::Config& track,double theta){
    constexpr int Samples=256,Radius=14;
    constexpr double Spacing=9;
    cv::Vec2d u(std::cos(theta),std::sin(theta)),n(-u[1],u[0]);
    auto origin=track.pivot+track.normalOffset*n;
    std::vector<Search> windows;std::optional<glint::Pair> last;
    for(int i=0;i<=Samples;++i){
        auto world=origin+(track.sMin+(track.sMax-track.sMin)*i/Samples)*u;
        glint::Pair pair;
        try{
            auto p=glint::forward({world[0]-track.camera[0],0,track.camera[1]-world[1]},rig);
            pair={cv::Point2d(p[0],p[1]),cv::Point2d(p[2],p[3])};
            if(!rig.distortion.empty()){
                std::vector<cv::Point3d> rays;
                for(auto q:pair)rays.emplace_back((q.x-rig.k(0,2))/rig.k(0,0),(q.y-rig.k(1,2))/rig.k(1,1),1.);
                std::vector<cv::Point2d> distorted;
                cv::projectPoints(rays,cv::Vec3d(0,0,0),cv::Vec3d(0,0,0),rig.k,rig.distortion,distorted);
                pair={distorted[0],distorted[1]};
            }
        }catch(const std::exception&){last.reset();continue;}
        auto visible=[&](cv::Point2d p){return p.x>=0&&p.x<rig.width&&p.y>=0&&p.y<rig.height;};
        if(!visible(pair[0])||!visible(pair[1])){last.reset();continue;}
        if(last&&pairDistance(*last,pair)<Spacing)continue;
        // Fail closed on an excessively wide or discontinuous calibration.
        if((last&&pairDistance(*last,pair)>2*Spacing)||windows.size()==2*MaxRecoveryTiles)return {};
        for(auto p:pair)windows.push_back({p.x,p.y,Radius});
        last=pair;
    }
    return windows;
}
struct RecoveryCandidate {
    glint::Pair points;
    PairObservation observation;
    double saturated;
};
struct RecoveryResult {
    std::optional<RecoveryCandidate> candidate;
    const char* status="no_candidate";
};
class RailRecovery {
public:
    RecoveryResult scan(const cv::cuda::GpuMat& gpu,const glint::Rig& rig,const rail::Config& track,const rail::Pitch& pitch,bool green){
        if(!lastTheta_||*lastTheta_!=pitch.theta){
            windows_=recoveryWindows(rig,track,pitch.theta);
            if(!windows_.empty())check(cudaMemcpy(searches_.get(),windows_.data(),windows_.size()*sizeof(Search),cudaMemcpyHostToDevice));
            lastTheta_=pitch.theta;
        }
        if(windows_.empty())return {std::nullopt,"no_search_windows"};
        extract<<<static_cast<unsigned int>(windows_.size()),256>>>(gpu.ptr<uchar3>(),gpu.step,gpu.cols,gpu.rows,{},{},blobs_.get(),green,searches_.get());
        check(cudaGetLastError());
        check(cudaMemcpy(host_.data(),blobs_.get(),windows_.size()*sizeof(Candidates),cudaMemcpyDeviceToHost));
        RecoveryResult result;
        std::optional<glint::Pair> first;
        for(size_t tile=0;tile<windows_.size();tile+=2)
            for(int i=0;i<host_[tile].count;++i)for(int j=0;j<host_[tile+1].count;++j){
                const auto& a=host_[tile].values[i];const auto& b=host_[tile+1].values[j];
                glint::Pair points={cv::Point2d(a.x,a.y),cv::Point2d(b.x,b.y)};
                if(cv::norm(points[0]-points[1])<3)continue;
                auto fit=verifyRail(points,rig,track,pitch);
                if(!fit.position)continue;
                if(first&&pairDistance(*first,points)>2)return {std::nullopt,"ambiguous"};
                if(!first)first=points;
                if(!result.candidate||fit.fit.rms<result.candidate->observation.fit.rms)
                    result.candidate=RecoveryCandidate{points,fit,std::max(a.saturated,b.saturated)};
            }
        if(result.candidate)result.status="pending";
        return result;
    }
private:
    DeviceBuffer<Search> searches_{2*MaxRecoveryTiles};
    DeviceBuffer<Candidates> blobs_{2*MaxRecoveryTiles};
    std::array<Candidates,2*MaxRecoveryTiles> host_{};
    std::optional<double> lastTheta_;
    std::vector<Search> windows_;
};
void selfTest(){
    glint::Rig rig;double f=500/std::tan(CV_PI/6);rig.k={f,0,399.5,0,f,299.5,0,0,1};
    for(auto center:{cv::Vec3d(-.05,0,.251),cv::Vec3d(.10,.03,.251),cv::Vec3d(.02,-.02,.3)}){
        rig.lights={cv::Vec3d(0,-.25,0),cv::Vec3d(0,.25,0)};auto p=glint::forward(center,rig);glint::Pair pair={cv::Point2d(p[0],p[1]),cv::Point2d(p[2],p[3])};auto fit=glint::solve(pair,rig);
        if(!fit.accepted||cv::norm(fit.center-center)>1e-7)throw std::runtime_error("Glint inverse check failed");
        for(auto light:rig.lights){auto point=glint::reflectedPoint(center,rig.radius,light),normal=(point-center)/rig.radius,incoming=(point-light)/cv::norm(point-light),outgoing=-point/cv::norm(point);
            if(cv::norm(incoming-2*incoming.dot(normal)*normal-outgoing)>1e-9)throw std::runtime_error("Reflected ray check failed");}
    }
    rig.distortion={-.12,.02,.001,-.001,0};cv::Vec3d center(.08,.03,.251);auto ideal=glint::forward(center,rig);
    std::vector<cv::Point3d> rays;for(int i=0;i<2;++i)rays.emplace_back((ideal[2*i]-rig.k(0,2))/rig.k(0,0),(ideal[2*i+1]-rig.k(1,2))/rig.k(1,1),1.);
    std::vector<cv::Point2d> raw;cv::projectPoints(rays,cv::Vec3d(0,0,0),cv::Vec3d(0,0,0),rig.k,rig.distortion,raw);
    auto fitted=glint::solve(glint::rectify({raw[0],raw[1]},rig),rig);if(!fitted.accepted||cv::norm(fitted.center-center)>1e-6)throw std::runtime_error("Glint point undistortion check failed");
    std::cout<<"PASS: native near-field reflection direction and inverse geometry\n";
}
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
}

int main(int argc,char** argv)try{
    std::string input,rigPath,output,timestamps,timing,trackPath,encoderPath,indexPath;int limit=100000;bool enableRecovery=false,enableOutline=false,verifyRecoveryOutline=false,standaloneOutline=false,green=false;
    for(int i=1;i<argc;++i){std::string a=argv[i];auto next=[&](){if(i+1>=argc)throw std::runtime_error("Missing argument value");return std::string(argv[++i]);};
        if(a=="--self-test"){selfTest();return 0;}else if(a=="--input")input=next();else if(a=="--rig")rigPath=next();else if(a=="--output")output=next();
        else if(a=="--timestamps")timestamps=next();else if(a=="--timing-profile")timing=next();else if(a=="--track-rig")trackPath=next();else if(a=="--encoder")encoderPath=next();else if(a=="--encoder-index")indexPath=next();else if(a=="--rail-recovery")enableRecovery=true;else if(a=="--outline-fallback")enableOutline=true;else if(a=="--outline-verify-recovery")verifyRecoveryOutline=true;else if(a=="--outline-standalone")standaloneOutline=true;else if(a=="--glint-color"){
            auto color=next();if(color!="gray"&&color!="green")throw std::runtime_error("--glint-color requires gray or green");green=color=="green";
        }else if(a=="--limit")limit=std::stoi(next());else throw std::runtime_error("Unknown argument: "+a);}
    if(input.empty()||rigPath.empty()||output.empty()||limit<1)throw std::runtime_error("ball_tracker_glint --input VIDEO --rig JSON --output DIR [--timestamps CSV --timing-profile JSON] [--track-rig JSON --encoder CSV [--encoder-index CSV] [--rail-recovery [--outline-verify-recovery]] [--outline-fallback | --outline-standalone]] [--glint-color gray|green]");
    if(verifyRecoveryOutline&&!enableRecovery)throw std::runtime_error("--outline-verify-recovery requires --rail-recovery");
    if(enableOutline&&standaloneOutline)throw std::runtime_error("Choose one outline mode: --outline-fallback or --outline-standalone");
    auto rig=readRig(rigPath);cv::VideoCapture capture(input,cv::CAP_FFMPEG);if(!capture.isOpened())throw std::runtime_error("Cannot decode video");
    FrameTimebase timebase(timestamps,timing,capture.get(cv::CAP_PROP_FPS));std::filesystem::create_directories(output);
    if(trackPath.empty()!=encoderPath.empty())throw std::runtime_error("--track-rig and --encoder must be supplied together");
    if(trackPath.empty()&&(!indexPath.empty()||enableRecovery||enableOutline||standaloneOutline))throw std::runtime_error("--encoder-index, --rail-recovery and the outline modes require track mode");
    std::optional<rail::Config> track;std::unique_ptr<rail::PitchStream> encoder;std::unique_ptr<rail::Filter> motion;
    if(!trackPath.empty()){
        if(timestamps.empty())throw std::runtime_error("Track mode requires shared FPGA-format --timestamps and --timing-profile");
        track=rail::Config::read(trackPath);encoder=std::make_unique<rail::PitchStream>(encoderPath,*track,indexPath);motion=std::make_unique<rail::Filter>(*track);
        // Bearing-midpoint equality is only implemented for this calibrated
        // top-down layout: LED baseline crosses the optical axis normal to x/z.
        if(std::abs(rig.k(0,1))>1e-12||std::abs(rig.lights[0][0])+std::abs(rig.lights[1][0])+std::abs(rig.lights[0][2])+std::abs(rig.lights[1][2])>1e-9||
            std::abs(rig.lights[0][1]+rig.lights[1][1])>1e-9)throw std::runtime_error("Track mode currently requires symmetric camera-plane LEDs on camera y axis and zero intrinsic skew");
    }
    {std::ofstream pending(std::filesystem::path(output)/"summary.json");if(!pending)throw std::runtime_error("Cannot write summary");pending<<"{\"status\":\"in_progress\"}\n";}
    std::ofstream csv(std::filesystem::path(output)/"glints.csv");if(!csv)throw std::runtime_error("Cannot write trace");
    csv<<std::setprecision(17)<<"frame,time_s,accepted,missed,process_ms,camera_x_m,camera_y_m,camera_z_m,fit_rms_px,depth_sigma_m,midpoint_x,midpoint_y,gap_px,p1x,p1y,p2x,p2y,saturated_fraction,decode_ms,gpu_ms,solve_ms,frame_id,timestamp_ticks,time_reference,exposure_time_valid,image_accepted,tracking_source,recovery_status,recovery_ms\n";
    std::ofstream states;if(track){states.open(std::filesystem::path(output)/"rail_state.csv");if(!states)throw std::runtime_error("Cannot write rail state");
        states<<std::setprecision(17)<<"frame,frame_id,timestamp_ticks,time_s,theta_valid,theta_reason,encoder_count,encoder_age_s,theta_rad,observation_accepted,observation_used,state,status,derivatives_valid,updates,s_observed_m,observation_sigma_m,s_m,velocity_m_s,acceleration_m_s2,direction,s_next_m,prediction_horizon_s,sigma_m,next_sigma_m,observation_age_s,world_x_m,world_z_m,prediction_valid,velocity_sigma_m_s,acceleration_sigma_m_s2,rail_ms,angle_reference,index_reference_valid,reference_count,observation_source,outline_support,outline_ms,trusted_observation_age_s,outline_status,state_observation_source,velocity_valid,velocity_quality,feedback_velocity_m_s,observation_rejected,consecutive_rejections\n";}
    DeviceBuffer<Candidates> device(2);
    auto recovery=enableRecovery?std::make_unique<RailRecovery>():nullptr;
    std::optional<glint::Pair> pendingRecovery;
    int recoveryCount=0,outlineCount=0;
    rail::State prior;
    std::optional<double> lastTrusted,lastOutline;
    int outlineStreak=0;
    const char* stateSource="none";
    cv::cuda::GpuMat gpu;glint::Pair predicted=rig.seed,velocity{},previous{};
    bool haveCenter=false,havePoints=false,haveVelocity=false,ended=false;cv::Vec3d center;int missed=0,acceptedCount=0,index=0;double lastTime=0,predictionTime=0;
    for(;index<limit;++index){auto decodeStart=Clock::now();cv::Mat frame;if(!capture.read(frame)){ended=true;break;}double decodeMs=elapsed(decodeStart);
        if(frame.cols!=rig.width||frame.rows!=rig.height||frame.type()!=CV_8UC3)throw std::runtime_error("Input resolution/type mismatch");
        auto stamp=timebase.sample(index,capture.get(cv::CAP_PROP_POS_MSEC)*.001);
        if(haveVelocity)for(int i=0;i<2;++i)predicted[i]+=velocity[i]*(stamp.time-predictionTime);
        auto start=Clock::now();rail::Pitch pitch;if(track)pitch=encoder->sample(stamp,timebase.tickHz());auto gpuStart=Clock::now();gpu.upload(frame);
        const bool globalSearch=recovery&&missed>=2&&pitch.valid;
        Candidates blobs[2]{};
        if(!globalSearch){
            int halfwidth=index>0&&!haveVelocity?32:std::max(10,std::min(44,10+missed*8));
            extract<<<2,256>>>(gpu.ptr<uchar3>(),gpu.step,gpu.cols,gpu.rows,{predicted[0].x,predicted[0].y,halfwidth},{predicted[1].x,predicted[1].y,halfwidth},device.get(),green);check(cudaGetLastError());
            check(cudaMemcpy(blobs,device.get(),sizeof(blobs),cudaMemcpyDeviceToHost));
        }
        double gpuMs=elapsed(gpuStart);auto solveStart=Clock::now();
        struct Proposal{double cost;Blob a,b;};std::vector<Proposal> proposals;auto separation=predicted[0]-predicted[1];
        for(int a=0;a<blobs[0].count;++a)for(int b=0;b<blobs[1].count;++b){auto pa=blobs[0].values[a],pb=blobs[1].values[b];cv::Point2d delta(pa.x-pb.x,pa.y-pb.y);
            if(cv::norm(delta)<3||cv::norm(delta-separation)>std::max(2.,.15*cv::norm(separation)))continue;
            proposals.push_back({pa.distance*pa.distance+pb.distance*pb.distance,pa,pb});}
        std::sort(proposals.begin(),proposals.end(),[](auto a,auto b){return a.cost<b.cost;});bool accepted=false,imageAccepted=false;glint::Fit fit;glint::Pair points;double saturated=0;
        std::optional<rail::Position> measured;double measurementVariance=0;
        for(size_t i=0;i<std::min(size_t(8),proposals.size());++i){auto p=proposals[i];points={cv::Point2d(p.a.x,p.a.y),cv::Point2d(p.b.x,p.b.y)};
            try{
                if(track){
                    auto verified=verifyRail(points,rig,*track,pitch);
                    fit=verified.fit;measured=verified.position;measurementVariance=verified.variance;
                    if(fit.accepted&&!pitch.valid){imageAccepted=true;saturated=std::max(p.a.saturated,p.b.saturated);break;}
                }else fit=glint::solve(glint::rectify(points,rig),rig,haveCenter?&center:nullptr);
                if(fit.accepted){accepted=imageAccepted=true;saturated=std::max(p.a.saturated,p.b.saturated);break;}
            }catch(const std::exception&){}
        }
        const char* source=imageAccepted?"local":"none";
        const char* recoveryStatus="idle";
        double recoveryMs=0;
        if(globalSearch){
            auto recoveryStart=Clock::now();
            auto result=recovery->scan(gpu,rig,*track,pitch,green);
            recoveryStatus=result.status;
            if(verifyRecoveryOutline&&result.candidate){
                double s=result.candidate->observation.position->s;
                auto outlineFit=outline::observe(frame,rig,*track,pitch.theta,s);
                if(!outlineFit||std::abs(outlineFit->s-s)>std::min(.0015,4/outlineFit->pixelsPerMetre)){
                    result.candidate.reset();
                    recoveryStatus="outline_unverified";
                }
            }
            if(result.candidate){
                auto& found=*result.candidate;
                if(pendingRecovery&&stamp.droppedBefore==0&&stamp.dt<=1.5*stamp.horizon&&pairDistance(*pendingRecovery,found.points)<=32){
                    points=found.points;fit=found.observation.fit;measured=found.observation.position;
                    measurementVariance=found.observation.variance;saturated=found.saturated;
                    accepted=imageAccepted=true;source="rail_recovery";recoveryStatus="confirmed";++recoveryCount;
                    // Do not derive an image velocity across a lost interval.
                    havePoints=haveVelocity=false;velocity={};pendingRecovery.reset();
                }else pendingRecovery=found.points;
            }else pendingRecovery.reset();
            recoveryMs=elapsed(recoveryStart);
        }else pendingRecovery.reset();
        if(accepted){++acceptedCount;center=fit.center;haveCenter=true;}
        if(imageAccepted){missed=0;
            if(havePoints){for(int i=0;i<2;++i){auto observed=(points[i]-previous[i])*(1./(stamp.time-lastTime));velocity[i]=haveVelocity?velocity[i]*.4+observed*.6:observed;}haveVelocity=true;}
            previous=points;lastTime=stamp.time;havePoints=true;for(int i=0;i<2;++i)predicted[i]=points[i]+velocity[i]*stamp.horizon;
        }else{++missed;for(int i=0;i<2;++i){if(missed<10)predicted[i]+=velocity[i]*stamp.horizon;else velocity[i]*=.5;}}
        predictionTime=stamp.time+stamp.horizon;
        std::optional<outline::Observation> silhouette;
        double outlineMs=0;
        const char* outlineStatus="idle";
        if(standaloneOutline){
            if(accepted||!pitch.valid){
                lastOutline.reset();outlineStreak=0;
            }else{
                auto outlineStart=Clock::now();
                bool consecutive=lastOutline&&stamp.droppedBefore==0&&stamp.dt<=1.5*stamp.horizon;
                std::optional<outline::Observation> candidate;
                if(consecutive&&outlineStreak>=3&&prior.valid&&prior.derivativesValid){
                    double s=prior.s+prior.velocity*stamp.dt+.5*prior.acceleration*stamp.dt*stamp.dt;
                    candidate=outline::observe(frame,rig,*track,pitch.theta,s);
                    if(!candidate)consecutive=false;
                }
                if(!candidate)candidate=outline::acquire(frame,rig,*track,pitch.theta);
                if(candidate){
                    // At most 0.45 m/s while establishing identity without LEDs.
                    consecutive=consecutive&&std::abs(candidate->s-*lastOutline)<=.45*stamp.dt;
                    outlineStreak=consecutive?std::min(3,outlineStreak+1):1;
                    lastOutline=candidate->s;
                    if(outlineStreak>=3){silhouette=candidate;outlineStatus="standalone";++outlineCount;}
                    else outlineStatus="pending";
                }else{
                    outlineStatus="no_unique_outline";lastOutline.reset();outlineStreak=0;
                }
                outlineMs=elapsed(outlineStart);
            }
        }else if(enableOutline&&!accepted&&pitch.valid&&prior.valid&&prior.derivativesValid&&lastTrusted&&
           stamp.time-*lastTrusted<=track->maxPredictionGap&&
           std::string_view(recoveryStatus)!="pending"&&std::string_view(recoveryStatus)!="ambiguous"){
            auto outlineStart=Clock::now();
            auto forecast=prior.s+prior.velocity*stamp.dt+.5*prior.acceleration*stamp.dt*stamp.dt;
            silhouette=outline::observe(frame,rig,*track,pitch.theta,forecast);
            outlineMs=elapsed(outlineStart);
            if(silhouette){++outlineCount;outlineStatus="continuation";}
        }
        double solveMs=elapsed(solveStart),railMs=0;rail::State state;
        if(track){
            auto railStart=Clock::now();
            std::optional<double> observation;
            if(measured)observation=measured->s;
            if(silhouette){observation=silhouette->s;measurementVariance=silhouette->variance;}
            auto source=measured?rail::ObservationSource::Glint:silhouette?rail::ObservationSource::Outline:
                rail::ObservationSource::Unknown;
            state=motion->step(stamp.time,stamp.horizon,observation,measurementVariance,!silhouette||standaloneOutline,source);
            prior=state;
            if(measured&&state.observed){lastTrusted=stamp.time;stateSource="glint";}
            if(silhouette&&state.observed)stateSource=standaloneOutline?"outline_standalone":"outline_continuation";
            railMs=elapsed(railStart);
        }
        double ms=elapsed(start);csv<<index<<','<<stamp.time<<','<<accepted<<','<<missed<<','<<ms;
        if(accepted){auto mid=(points[0]+points[1])*.5;csv<<','<<center[0]<<','<<center[1]<<','<<center[2]<<','<<fit.rms<<',';if(!track)csv<<fit.depthSigma;csv<<','<<mid.x<<','<<mid.y<<','<<cv::norm(points[0]-points[1])
            <<','<<points[0].x<<','<<points[0].y<<','<<points[1].x<<','<<points[1].y<<','<<saturated;}
        else if(imageAccepted){auto mid=(points[0]+points[1])*.5;csv<<",,,,,,"<<mid.x<<','<<mid.y<<','<<cv::norm(points[0]-points[1])<<','<<points[0].x<<','<<points[0].y<<','<<points[1].x<<','<<points[1].y<<','<<saturated;}
        else csv<<",,,,,,,,,,,,,";
        csv<<','<<decodeMs<<','<<gpuMs<<','<<solveMs<<','<<stamp.frameId<<','<<stamp.ticks<<','<<stamp.reference<<','<<stamp.exposureMapped<<','<<imageAccepted<<','<<source<<','<<recoveryStatus<<','<<recoveryMs<<'\n';
        if(track){
            // Empty numeric fields mean unavailable; predictions never become
            // accepted camera observations, and warm-up derivatives stay blank.
            std::vector<std::string> fields;auto text=[](auto value){std::ostringstream s;s<<std::setprecision(17)<<value;return s.str();};
            fields={text(index),text(stamp.frameId),text(stamp.ticks),text(stamp.time),text(pitch.valid),pitch.reason,text(pitch.count),text(pitch.age),pitch.valid?text(pitch.theta):"",
                text(accepted||silhouette.has_value()),text(state.observed),state.valid?"valid":"invalid",state.status,text(state.derivativesValid),text(state.updates),measured?text(measured->s):silhouette?text(silhouette->s):"",(measured||silhouette)?text(std::sqrt(measurementVariance)):"",
                state.valid?text(state.s):"",state.derivativesValid?text(state.velocity):"",state.derivativesValid?text(state.acceleration):"",
                state.derivativesValid?text(state.velocity>track->directionDeadband?1:state.velocity<-track->directionDeadband?-1:0):"",state.predictionValid?text(state.nextS):"",text(stamp.horizon),
                state.valid?text(state.sigma):"",state.predictionValid?text(state.nextSigma):"",state.valid?text(state.observationAge):"","","",text(state.predictionValid),
                state.derivativesValid?text(state.velocitySigma):"",state.derivativesValid?text(state.accelerationSigma):"",text(railMs),track->referenceMode,text(track->referenceMode=="z_index"&&pitch.referenceValid),pitch.referenceValid?text(pitch.referenceCount):"",
                measured?"glint":silhouette?"outline":"none",silhouette?text(silhouette->support):"",text(outlineMs),
                state.valid&&lastTrusted?text(stamp.time-*lastTrusted):"",outlineStatus,state.valid?stateSource:"none",
                text(state.velocityValid),state.velocityQuality,state.velocityValid?text(state.velocity):"",
                text(state.observationRejected),text(state.consecutiveRejections)};
            if(state.valid&&pitch.valid){cv::Vec2d u(std::cos(pitch.theta),std::sin(pitch.theta)),n(-u[1],u[0]);auto world=track->pivot+state.s*u+track->normalOffset*n;fields[26]=text(world[0]);fields[27]=text(world[1]);}
            for(size_t i=0;i<fields.size();++i){if(i)states<<',';states<<fields[i];}states<<'\n';
        }
    }
    timebase.finish(index,ended);
    std::ofstream summary(std::filesystem::path(output)/"summary.json");summary<<"{\"status\":\"finished\",\"experimental\":true,\"parameters_placeholder\":true,\"model\":\""<<(track?"bearing_encoder_rail":"near_field_point_lights")<<"\",\"rail_synthetic_only\":"<<(track&&track->synthetic?"true":"false")<<",\"pixel_sigma_assumed\":"<<(track?track->pixelSigma:.1)<<",\"candidate_return_bytes\":"<<2*sizeof(Candidates)<<",\"frames\":"<<index<<",\"accepted\":"<<acceptedCount<<",\"rail_recovery_enabled\":"<<(enableRecovery?"true":"false")<<",\"rail_recoveries\":"<<recoveryCount<<",\"outline_fallback_enabled\":"<<(enableOutline?"true":"false")<<",\"outline_observations\":"<<outlineCount<<",\"outline_standalone_enabled\":"<<(standaloneOutline?"true":"false")<<",\"glint_color\":\""<<(green?"green":"gray")<<"\",\"recovery_outline_verification_enabled\":"<<(verifyRecoveryOutline?"true":"false")<<",\"timebase\":"<<timebase.metadataJson()<<"}\n";
    std::cout<<"frames="<<index<<" accepted="<<acceptedCount<<" (experimental point-light model)\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
