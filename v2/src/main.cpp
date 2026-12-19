#include "gpu_front.hpp"
#include "arc_motion.hpp"
#include "kinematics.hpp"
#include "frame_timebase.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>

namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static void stats(std::ostream& f,std::vector<double> v){
    if(v.empty()){f<<"null";return;}std::sort(v.begin(),v.end());
    f<<"{\"n\":"<<v.size()<<",\"mean\":"<<std::accumulate(v.begin(),v.end(),0.)/v.size()<<",\"p50\":"<<v[size_t(.5*(v.size()-1))]<<",\"p95\":"<<v[size_t(.95*(v.size()-1))]<<",\"p99\":"<<v[size_t(.99*(v.size()-1))]<<",\"max\":"<<v.back()<<"}";
}
static std::pair<cv::Point2d,double> initialize(const cv::Mat& gray){
    cv::Mat mask;cv::threshold(gray,mask,0,255,cv::THRESH_BINARY|cv::THRESH_OTSU);
    std::vector<std::vector<cv::Point>> contours;cv::findContours(mask,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
    double best=0,r=0;cv::Point2d c;
    for(auto& contour:contours){double a=cv::contourArea(contour),p=cv::arcLength(contour,true);
        if(a<80||a>gray.total()*.15||p<=0||4*CV_PI*a/(p*p)<.65)continue;
        if(a>best){auto m=cv::moments(contour);c={m.m10/m.m00,m.m01/m.m00};r=std::sqrt(a/CV_PI);best=a;}}
    if(r==0)throw std::runtime_error("Initialization requires a full bright circle or --seed X Y R in the processing coordinate system");
    return {c,r};
}
int main(int argc,char** argv)try{
    auto applicationBegin=Clock::now();
    std::string input,outdir="results-v2",calibration,kinematicsProfile,timestampCsv,timingProfile,radiusDynamics="slow";bool video=true,hasSeed=false;cv::Point2d seed;double seedRadius=0;int maxFrames=100000;
    for(int i=1;i<argc;++i){std::string a=argv[i];auto next=[&](){if(i+1>=argc)throw std::runtime_error("Missing value: "+a);return std::string(argv[++i]);};
        if(a=="--input")input=next();else if(a=="--output")outdir=next();else if(a=="--calibration")calibration=next();else if(a=="--kinematics")kinematicsProfile=next();else if(a=="--no-video")video=false;else if(a=="--max-frames")maxFrames=std::stoi(next());
        else if(a=="--timestamps")timestampCsv=next();else if(a=="--timing-profile")timingProfile=next();
        else if(a=="--radius-dynamics")radiusDynamics=next();
        else if(a=="--seed"){seed.x=std::stod(next());seed.y=std::stod(next());seedRadius=std::stod(next());hasSeed=true;}
        else throw std::runtime_error("Unknown argument: "+a);
    }
    if(input.empty())throw std::runtime_error("ball_tracker_v2 --input VIDEO --output DIR [--calibration YAML] [--kinematics JSON] [--timestamps CSV --timing-profile JSON] [--radius-dynamics slow|adaptive] [--seed X Y R] [--no-video]");
    if(maxFrames<=0)throw std::runtime_error("--max-frames must be positive");
    if(radiusDynamics!="slow"&&radiusDynamics!="adaptive")throw std::runtime_error("--radius-dynamics must be slow or adaptive");
    if(hasSeed&&(!std::isfinite(seed.x)||!std::isfinite(seed.y)||seedRadius<4||!std::isfinite(seedRadius)))throw std::runtime_error("Invalid seed");
    cv::setNumThreads(4);fs::create_directories(outdir);
    GpuFront front(calibration);cv::VideoCapture capture(input,cv::CAP_FFMPEG);
    if(!capture.isOpened())throw std::runtime_error("Cannot open video with FFmpeg backend");
    double fps=capture.get(cv::CAP_PROP_FPS);if(!(fps>0&&fps<2000))throw std::runtime_error("Invalid video FPS");
    FrameTimebase timebase(timestampCsv,timingProfile,fps);
    if(!timingProfile.empty()){
        fs::path used=fs::path(outdir)/"timing_profile_used.json";
        if(fs::weakly_canonical(timingProfile)!=fs::weakly_canonical(used))fs::copy_file(timingProfile,used,fs::copy_options::overwrite_existing);
    }
    std::unique_ptr<ArcMotion> motion;std::unique_ptr<PlanarKinematics> kinematics;cv::VideoWriter writer;cv::Mat frame;
    std::ofstream trace(fs::path(outdir)/"track.csv");if(!trace)throw std::runtime_error("Cannot write trace");
    std::ofstream latencyTrace(fs::path(outdir)/"latency.csv");if(!latencyTrace)throw std::runtime_error("Cannot write latency trace");
    latencyTrace<<std::setprecision(10)<<"frame,decode_ms,preprocess_ms,initialization_ms,predict_ms,template_ms,edges_ms,update_ms,geometry_ms,algorithm_ms,result_ready_ms,trace_ms,visualization_ms,iteration_ms,frame_budget_ms,warmup\n";
    std::map<std::string,std::vector<double>> latency;
    constexpr int warmupFrames=30;
    int algorithmDeadlineMisses=0,resultDeadlineMisses=0,iterationDeadlineMisses=0;
    double firstResultMs=0,firstFrameReadyMs=0,frameBudgetMs=1000/fps;
    trace<<std::setprecision(17)<<"frame,time_s,mode,accepted,prior_dominated,center_x,center_y,radius,edge_count,inlier_count,arc_degrees,fit_rms,data_condition,posterior_major_sigma,vx_px_s,vy_px_s,next_x,next_y,prediction_time_s,prediction_valid,template_score,process_ms,ax_px_s2,ay_px_s2,kinematics_enabled,kinematics_available,parameters_placeholder,physical_parameters_calibrated,model_state_valid,metric_prediction_valid,direction_valid,x_m,y_m,vx_m_s,vy_m_s,speed_m_s,heading_deg,ax_m_s2,ay_m_s2,accel_magnitude_m_s2,tangential_accel_m_s2,next_x_m,next_y_m,tracking_position_sigma_m,expected_radius_px_approx,observed_expected_radius_ratio,frame_id,timestamp_ticks,event_relative_s,dt_s,dropped_before,timestamp_source,time_reference,exposure_time_valid,timestamp_synthetic,prediction_horizon_s,radius_rate_px_s,radius_sigma_px\n";
    int index=0,missed=0,sinceReset=0;double lastFullRadius=0;std::vector<double> processing;std::map<std::string,int> modes;
    std::uint64_t dropped=0;
    while(index<maxFrames){
        auto iterationBegin=Clock::now();
        if(!capture.read(frame))break;
        double decodeMs=elapsed(iterationBegin);
        auto stamp=timebase.sample(index,capture.get(cv::CAP_PROP_POS_MSEC)*.001);
        double t=stamp.time,dt=stamp.dt;dropped+=stamp.droppedBefore;
        frameBudgetMs=1000*stamp.horizon;
        auto begin=Clock::now();front.process(frame);double preprocessMs=elapsed(begin);
        auto initBegin=Clock::now();
        if(index==0){
            if(timebase.referenceRawRow()>=frame.rows)throw std::runtime_error("Timing: reference_raw_row outside input image");
            if(!kinematicsProfile.empty()){
                KinematicsCamera context{frame.size(),front.processingCameraMatrix(),front.calibrated(),front.syntheticCalibration()};
                kinematics=std::make_unique<PlanarKinematics>(kinematicsProfile,context);
                fs::path used=fs::path(outdir)/"kinematics_profile_used.json";
                if(fs::weakly_canonical(kinematicsProfile)!=fs::weakly_canonical(used))fs::copy_file(kinematicsProfile,used,fs::copy_options::overwrite_existing);
                std::ofstream model(fs::path(outdir)/"kinematics_model.json");model<<kinematics->metadataJson();
            }
            if(!hasSeed){auto init=initialize(front.initializationGray());seed=init.first;seedRadius=init.second;}
            front.setTemplate(seed,seedRadius);motion=std::make_unique<ArcMotion>(seed,seedRadius,radiusDynamics=="adaptive");
            lastFullRadius=seedRadius;
            if(video){writer.open((fs::path(outdir)/"annotated.avi").string(),cv::VideoWriter::fourcc('M','J','P','G'),fps,frame.size());if(!writer.isOpened())throw std::runtime_error("Cannot create annotated video");}
        }
        double initializationMs=index==0?elapsed(initBegin):0;
        auto predictBegin=Clock::now();motion->predict(dt);double predictionSigma=motion->majorSigma();
        double predictMs=elapsed(predictBegin);
        double searchRadius=missed>=10?lastFullRadius:motion->radius();
        auto matchBegin=Clock::now();auto peak=front.match(motion->center(),searchRadius,missed,predictionSigma);
        double templateMs=elapsed(matchBegin);
        cv::Point2d edgeCenter=motion->center();
        double peakGate=std::max({15.,motion->radius()*.6,std::min(80.,4*predictionSigma)});
        if(peak.score>.82&&(missed>=10||cv::norm(peak.center-edgeCenter)<peakGate))edgeCenter=peak.center;
        auto edgeBegin=Clock::now();
        auto edges=front.edges(edgeCenter,searchRadius,std::clamp(searchRadius*.32+missed*.6,5.,18.),peak.score>.9);
        double edgesMs=elapsed(edgeBegin);auto updateBegin=Clock::now();
        bool reacquired=missed>=10&&peak.score>.85&&edges.size()>75;
        if(reacquired){motion=std::make_unique<ArcMotion>(edgeCenter,searchRadius,radiusDynamics=="adaptive");sinceReset=0;}
        auto update=motion->update(edges);std::string mode;
        if(update.accepted){mode=reacquired?"reacquired":update.spanDegrees>260?"full_contour":"arc_constrained";missed=0;}
        else{++missed;mode=missed<=10?"prediction_only":"lost";}
        if(update.accepted&&update.spanDegrees>260)lastFullRadius=motion->radius();
        bool valid=sinceReset>=8&&missed<=10&&motion->majorSigma()<2.;auto next=motion->forecast(stamp.horizon),center=motion->center(),velocity=motion->velocity();
        auto acceleration=motion->acceleration();KinematicsResult metric;
        double updateMs=elapsed(updateBegin);auto geometryBegin=Clock::now();
        if(kinematics)metric=kinematics->evaluate(center,velocity,acceleration,next,motion->radius(),motion->positionCovariance(),valid,valid);
        double geometryMs=elapsed(geometryBegin);
        double ms=elapsed(begin),resultReadyMs=elapsed(iterationBegin);
        if(index==0){firstResultMs=elapsed(applicationBegin);firstFrameReadyMs=resultReadyMs;}
        if(index>=10)processing.push_back(ms);++modes[mode];
        auto traceBegin=Clock::now();
        trace<<index<<','<<t<<','<<mode<<','<<update.accepted<<','<<update.priorDominated<<','<<center.x<<','<<center.y<<','<<motion->radius()<<','<<edges.size()<<','<<update.inliers<<','<<update.spanDegrees<<','<<update.rms<<','<<update.dataCondition<<','<<motion->majorSigma()<<','<<velocity.x<<','<<velocity.y<<','<<next.x<<','<<next.y<<','<<t+stamp.horizon<<','<<valid<<','<<peak.score<<','<<ms
             <<','<<acceleration.x<<','<<acceleration.y<<','<<bool(kinematics)<<','<<metric.available<<','<<bool(kinematics&&kinematics->placeholder())<<','<<metric.parametersCalibrated<<','<<metric.modelStateValid<<','<<metric.predictionValid<<','<<metric.directionValid
             <<','<<metric.position.x<<','<<metric.position.y<<','<<metric.velocity.x<<','<<metric.velocity.y<<','<<metric.speed<<','<<metric.headingDegrees<<','<<metric.acceleration.x<<','<<metric.acceleration.y<<','<<metric.accelerationMagnitude<<','<<metric.tangentialAcceleration
             <<','<<metric.next.x<<','<<metric.next.y<<','<<metric.trackingPositionSigma<<','<<metric.expectedRadiusApprox<<','<<metric.radiusRatio
             <<','<<stamp.frameId<<',';
        if(stamp.hardware)trace<<stamp.ticks;
        trace<<','<<stamp.eventRelative<<','<<dt<<','<<stamp.droppedBefore<<','<<stamp.source<<','<<stamp.reference<<','<<stamp.exposureMapped<<','<<stamp.synthetic<<','<<stamp.horizon<<','<<motion->radiusRate()<<','<<motion->radiusSigma()<<'\n';
        double traceMs=elapsed(traceBegin);auto visualizationBegin=Clock::now();
        if(video){
            auto preview=front.previewBgr();
            if(update.accepted){for(auto p:edges)cv::circle(preview,{cvRound(p.x),cvRound(p.y)},1,{50,220,50},-1);cv::circle(preview,center,cvRound(motion->radius()),{60,160,60},1,cv::LINE_AA);}
            if(missed<=10)cv::drawMarker(preview,center,{0,230,255},cv::MARKER_CROSS,9,1);
            if(valid)cv::drawMarker(preview,next,{230,60,230},cv::MARKER_TILTED_CROSS,11,2);
            int timingY=kinematics?122:73;
            cv::rectangle(preview,{0,0,preview.cols,kinematics?138:88},{15,20,25},cv::FILLED);
            std::ostringstream label;label<<"CUDA V2 | "<<index<<" | "<<mode<<" | arc "<<std::fixed<<std::setprecision(0)<<update.spanDegrees<<" deg | "<<std::setprecision(2)<<ms<<" ms";
            cv::putText(preview,label.str(),{10,23},cv::FONT_HERSHEY_SIMPLEX,.5,{240,240,240},1,cv::LINE_AA);
            cv::putText(preview,front.calibrated()?"RECTIFIED pixels | GREEN edges | YELLOW posterior | MAGENTA next":"RAW pixels (uncalibrated) | GREEN edges | YELLOW posterior | MAGENTA next",{10,47},cv::FONT_HERSHEY_SIMPLEX,.43,{230,230,230},1,cv::LINE_AA);
            if(kinematics){
                std::ostringstream label;label<<(kinematics->placeholder()?"ASSUMED / PLACEHOLDER":"DECLARED CALIBRATED")<<(metric.modelStateValid?" | ":" | MODEL INVALID/WARMUP | ");
                if(metric.available)label<<std::fixed<<std::setprecision(3)<<"X "<<metric.position.x<<" m  Y "<<metric.position.y<<" m  speed "<<metric.speed<<" m/s";else label<<"geometry unavailable";
                cv::putText(preview,label.str(),{10,73},cv::FONT_HERSHEY_SIMPLEX,.43,kinematics->placeholder()?cv::Scalar(80,190,255):cv::Scalar(230,230,230),1,cv::LINE_AA);
                std::ostringstream dynamics;dynamics<<std::fixed;
                if(metric.directionValid)dynamics<<"dir "<<std::setprecision(1)<<metric.headingDegrees<<" deg";else dynamics<<"dir N/A";
                if(metric.available)dynamics<<std::setprecision(3)<<" | ax "<<metric.acceleration.x<<"  ay "<<metric.acceleration.y<<" m/s^2 | |a| "<<metric.accelerationMagnitude<<" m/s^2";
                cv::putText(preview,dynamics.str(),{10,98},cv::FONT_HERSHEY_SIMPLEX,.43,{230,230,230},1,cv::LINE_AA);
            }
            std::ostringstream timingLabel;timingLabel<<(stamp.synthetic?"SYNTHETIC ":"")<<stamp.source<<" | "<<(stamp.exposureMapped?"EXPOSURE MAP DECLARED":"EXPOSURE UNMAPPED")<<" | dt "<<std::fixed<<std::setprecision(2)<<dt*1000<<" ms | dropped "<<dropped<<" | r "<<motion->radius()<<" px | "<<radiusDynamics;
            cv::putText(preview,timingLabel.str(),{10,timingY},cv::FONT_HERSHEY_SIMPLEX,.41,{180,210,250},1,cv::LINE_AA);
            writer.write(preview);if(index==0||index==60||index==90||index==120)cv::imwrite((fs::path(outdir)/("frame_"+std::to_string(index)+".png")).string(),preview);
        }
        double visualizationMs=video?elapsed(visualizationBegin):0,iterationMs=elapsed(iterationBegin);
        latencyTrace<<index<<','<<decodeMs<<','<<preprocessMs<<','<<initializationMs<<','<<predictMs<<','<<templateMs<<','<<edgesMs<<','<<updateMs<<','<<geometryMs<<','<<ms<<','<<resultReadyMs<<','<<traceMs<<','<<visualizationMs<<','<<iterationMs<<','<<frameBudgetMs<<','<<(index<warmupFrames)<<'\n';
        if(index>=warmupFrames){
            for(auto sample:std::initializer_list<std::pair<const char*,double>>{{"decode_ms",decodeMs},{"preprocess_ms",preprocessMs},{"initialization_ms",initializationMs},{"predict_ms",predictMs},{"template_ms",templateMs},{"edges_ms",edgesMs},{"update_ms",updateMs},{"geometry_ms",geometryMs},{"algorithm_ms",ms},{"result_ready_ms",resultReadyMs},{"trace_ms",traceMs},{"visualization_ms",visualizationMs},{"iteration_ms",iterationMs}})latency[sample.first].push_back(sample.second);
            algorithmDeadlineMisses+=ms>frameBudgetMs;resultDeadlineMisses+=resultReadyMs>frameBudgetMs;iterationDeadlineMisses+=iterationMs>frameBudgetMs;
        }
        ++index;++sinceReset;
    }
    if(index==0)throw std::runtime_error("Empty input");
    timebase.finish(index,index<maxFrames);
    std::ofstream timeModel(fs::path(outdir)/"timing_model.json");timeModel<<timebase.metadataJson();
    std::ofstream summary(fs::path(outdir)/"summary.json");summary<<std::setprecision(9)<<"{\"frames\":"<<index<<",\"fps\":"<<fps<<",\"calibrated\":"<<(front.calibrated()?"true":"false")<<",\"coordinate_domain\":\""<<(front.calibrated()?"rectified_pixels":"raw_pixels")<<"\",\"timestamp_mode\":\""<<timebase.sourceMode()<<"\",\"timing_model\":"<<timebase.metadataJson()<<",\"dropped_frames_by_id\":"<<dropped<<",\"modes\":{";
    bool first=true;for(auto [name,count]:modes){if(!first)summary<<',';first=false;summary<<'"'<<name<<"\":"<<count;}summary<<"},\"radius_dynamics\":\""<<radiusDynamics<<"\",\"process_ms_after_10_frames\":";stats(summary,processing);summary<<",\"kinematics_enabled\":"<<(kinematics?"true":"false")<<",\"kinematics_model\":"<<(kinematics?kinematics->metadataJson():"null");
    summary<<",\"latency\":{\"warmup_frames\":"<<warmupFrames<<",\"visualization_enabled\":"<<(video?"true":"false")<<",\"scope\":\"host wall time with existing GPU completion waits; replay only, no sensor/transport/queue latency\",\"iteration_excludes\":\"latency.csv emission and profiling aggregation\",\"first_result_since_main_ms\":"<<firstResultMs<<",\"first_frame_result_ready_ms\":"<<firstFrameReadyMs<<",\"frame_budget_ms\":"<<frameBudgetMs<<",\"algorithm_deadline_misses\":"<<algorithmDeadlineMisses<<",\"result_ready_deadline_misses\":"<<resultDeadlineMisses<<",\"iteration_deadline_misses\":"<<iterationDeadlineMisses<<",\"steady_state\":{";
    first=true;for(const auto& [name,values]:latency){if(!first)summary<<',';first=false;summary<<'"'<<name<<"\":";stats(summary,values);}summary<<"}}}\n";
    std::cout<<"CUDA V2 frames="<<index;for(auto [name,count]:modes)std::cout<<' '<<name<<'='<<count;std::cout<<" output="<<outdir<<'\n';return 0;
}catch(const std::exception& error){std::cerr<<"ERROR: "<<error.what()<<'\n';return 1;}
