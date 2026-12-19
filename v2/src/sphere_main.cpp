#include "sphere_motion.hpp"
#include "gpu_front.hpp"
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
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>

namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static void stats(std::ostream& f,std::vector<double> v){if(v.empty()){f<<"null";return;}std::sort(v.begin(),v.end());
    f<<"{\"n\":"<<v.size()<<",\"mean\":"<<std::accumulate(v.begin(),v.end(),0.)/v.size()<<",\"p50\":"<<v[size_t(.5*(v.size()-1))]<<",\"p95\":"<<v[size_t(.95*(v.size()-1))]<<",\"p99\":"<<v[size_t(.99*(v.size()-1))]<<",\"max\":"<<v.back()<<"}";}
static std::pair<cv::Point2d,double> initialize(const cv::Mat& gray){
    cv::Mat mask;cv::threshold(gray,mask,0,255,cv::THRESH_BINARY|cv::THRESH_OTSU);
    std::vector<std::vector<cv::Point>> contours;cv::findContours(mask,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
    double best=0,r=0;cv::Point2d c;
    for(auto& points:contours){double a=cv::contourArea(points),p=cv::arcLength(points,true);
        if(a<80||a>gray.total()*.15||p<=0||4*CV_PI*a/(p*p)<.65)continue;
        if(a>best){auto m=cv::moments(points);c={m.m10/m.m00,m.m01/m.m00};r=std::sqrt(a/CV_PI);best=a;}}
    if(!r)throw std::runtime_error("Sphere initialization requires a complete bright silhouette or --seed X Y R");return {c,r};
}
int main(int argc,char** argv)try{
    auto appStart=Clock::now();std::string input,output="results-sphere",profile,calibration,csv,timing;
    bool video=true,seeded=false,stopped=false,diagnostics=false,localEdges=false,consensusEdges=false;cv::Point2d seed;double seedRadius=0;int limit=100000,repeats=1,loop=0,edgePolarity=0;std::string stopFile;
    for(int i=1;i<argc;++i){std::string a=argv[i];auto next=[&](){if(i+1>=argc)throw std::runtime_error("Missing value: "+a);return std::string(argv[++i]);};
        if(a=="--input")input=next();else if(a=="--output")output=next();else if(a=="--profile")profile=next();
        else if(a=="--calibration")calibration=next();else if(a=="--timestamps")csv=next();else if(a=="--timing-profile")timing=next();
        else if(a=="--max-frames")limit=std::stoi(next());else if(a=="--no-video")video=false;
        else if(a=="--repeat-video")repeats=std::stoi(next());else if(a=="--stop-file")stopFile=next();
        else if(a=="--diagnostics")diagnostics=true;
        else if(a=="--edge-polarity"){auto value=next();if(value=="bright")edgePolarity=1;else if(value=="dark")edgePolarity=-1;else if(value=="auto")edgePolarity=0;else throw std::runtime_error("edge-polarity requires auto, bright or dark");}
        else if(a=="--edge-mode"){auto value=next();localEdges=value=="local";consensusEdges=value=="consensus";if(value!="legacy"&&!localEdges&&!consensusEdges)throw std::runtime_error("edge-mode requires legacy, local or consensus");}
        else if(a=="--seed"){seed.x=std::stod(next());seed.y=std::stod(next());seedRadius=std::stod(next());seeded=true;}
        else throw std::runtime_error("Unknown argument: "+a);}
    if(input.empty()||profile.empty()||limit<=0||repeats<=0)throw std::runtime_error("ball_tracker_sphere --input VIDEO --profile JSON --output DIR [--calibration YAML] [--repeat-video N --stop-file PATH] [--no-video]");
    if(repeats>1&&!csv.empty())throw std::runtime_error("Cannot repeat hardware timestamp inputs");
    if((localEdges||consensusEdges)&&edgePolarity)throw std::runtime_error("local/consensus edges use both contrast signs; require edge-polarity auto");
    if(seeded&&(!std::isfinite(seed.x)||!std::isfinite(seed.y)||!std::isfinite(seedRadius)||seedRadius<4))throw std::runtime_error("Invalid seed");
    cv::setNumThreads(4);fs::create_directories(output);
    {std::ofstream pending(fs::path(output)/"summary.json");if(!pending)throw std::runtime_error("Cannot write summary");pending<<"{\"status\":\"in_progress\"}\n";}
    {std::ofstream options(fs::path(output)/"run_options.json");if(!options)throw std::runtime_error("Cannot write run options");
        options<<"{\"edge_mode\":\""<<(consensusEdges?"consensus":localEdges?"local":"legacy")<<"\",\"edge_polarity\":\""<<((localEdges||consensusEdges)?"per_edge":edgePolarity==1?"bright":edgePolarity==-1?"dark":"auto")
               <<"\",\"experimental_local_not_validated\":"<<(localEdges?"true":"false")<<",\"experimental_edge_mode\":"<<((localEdges||consensusEdges)?"true":"false")<<",\"diagnostics\":"<<(diagnostics?"true":"false")<<"}\n";}
    GpuFront front(calibration);cv::VideoCapture capture(input,cv::CAP_FFMPEG);if(!capture.isOpened())throw std::runtime_error("Cannot open video");
    double fps=capture.get(cv::CAP_PROP_FPS);FrameTimebase timebase(csv,timing,fps);
    std::ofstream trace(fs::path(output)/"sphere_track.csv");if(!trace)throw std::runtime_error("Cannot write sphere trace");
    std::ofstream diagnosticTrace,edgeTrace,associationTrace,candidateTrace;
    if(consensusEdges){associationTrace.open(fs::path(output)/"edge_association.csv");if(!associationTrace)throw std::runtime_error("Cannot write association trace");
        associationTrace<<std::setprecision(17)<<"frame,candidates,valid_hypotheses,support,alternative_support,density_ratio,ambiguous,association_accepted\n";
        if(diagnostics){candidateTrace.open(fs::path(output)/"edge_candidates.csv");if(!candidateTrace)throw std::runtime_error("Cannot write edge candidates");
            candidateTrace<<std::setprecision(17)<<"frame,ray,x,y,strength,normal_alignment\n";}}
    if(diagnostics){
        diagnosticTrace.open(fs::path(output)/"sphere_diagnostics.csv");edgeTrace.open(fs::path(output)/"sphere_edges.csv");
        if(!diagnosticTrace||!edgeTrace)throw std::runtime_error("Cannot write diagnostics");
        diagnosticTrace<<std::setprecision(17)<<"frame,prior_center_x,prior_center_y,prior_ellipse_x,prior_ellipse_y,prior_radius_px,template_x,template_y,template_score,template_used,edge_search_x,edge_search_y,p_xx,p_xy,p_xz,p_yy,p_yz,p_zz\n";
        edgeTrace<<std::setprecision(17)<<"frame,x,y,strength,normal_alignment\n";
    }
    trace<<std::setprecision(17)<<"frame,time_s,mode,accepted,state_valid,prediction_valid,parameters_placeholder,synthetic_geometry,center_x,center_y,ellipse_center_x,ellipse_center_y,area_radius_px,major_radius_px,edge_count,inlier_count,arc_degrees,fit_rms_px,data_condition,x_m,y_m,vx_m_s,vy_m_s,ax_m_s2,ay_m_s2,speed_m_s,heading_deg,position_sigma_m,velocity_sigma_m_s,acceleration_sigma_m_s2,camera_x_m,camera_y_m,camera_z_m,slant_range_m,ray_angle_deg,next_x_m,next_y_m,next_center_x,next_center_y,prediction_time_s,dt_s,frame_id,dropped_before,exposure_time_valid,preprocess_ms,template_ms,edges_ms,update_ms,process_ms,decode_ms,result_ready_ms,iteration_ms,visualization_ms,timestamp_ticks,event_relative_s,timestamp_source,time_reference,timestamp_synthetic,motion_constraint,plane_normal_offset_m,camera_vx_m_s,camera_vy_m_s,camera_vz_m_s,camera_ax_m_s2,camera_ay_m_s2,camera_az_m_s2,next_camera_x_m,next_camera_y_m,next_camera_z_m,camera_speed_m_s\n";
    std::unique_ptr<SphereGeometry> geometry;std::unique_ptr<SphereMotion> motion;cv::VideoWriter writer;cv::Mat frame;
    int index=0,missed=0,sinceReset=0,acceptedCount=0;double startup=0;std::vector<double> algorithmTimes,readyTimes,iterationTimes;
    SphereProjection lastObserved;
    while(index<limit){
        if(index%30==0&&!stopFile.empty()&&fs::exists(stopFile)){stopped=true;break;}
        auto iterationStart=Clock::now();
        if(!capture.read(frame)){
            if(++loop>=repeats)break;
            if(!capture.set(cv::CAP_PROP_POS_FRAMES,0)||!capture.read(frame))throw std::runtime_error("Cannot rewind repeated video");
        }
        double decode=elapsed(iterationStart);
        auto stamp=timebase.sample(index,capture.get(cv::CAP_PROP_POS_MSEC)*.001);auto begin=Clock::now();front.process(frame);double preprocess=elapsed(begin);
        if(index==0){
            if(timebase.referenceRawRow()>=frame.rows)throw std::runtime_error("Timing reference row outside image");
            geometry=std::make_unique<SphereGeometry>(profile,KinematicsCamera{frame.size(),front.processingCameraMatrix(),front.calibrated(),front.syntheticCalibration()});
            std::ofstream model(fs::path(output)/"sphere_model.json");model<<geometry->metadataJson();
            auto used=fs::path(output)/"sphere_profile_used.json";if(fs::weakly_canonical(profile)!=fs::weakly_canonical(used))fs::copy_file(profile,used,fs::copy_options::overwrite_existing);
            if(!timing.empty()){auto target=fs::path(output)/"timing_profile_used.json";if(fs::weakly_canonical(timing)!=fs::weakly_canonical(target))fs::copy_file(timing,target,fs::copy_options::overwrite_existing);}
            if(!seeded){auto init=initialize(front.initializationGray());seed=init.first;seedRadius=init.second;}
            front.setTemplate(seed,seedRadius);if(edgePolarity)front.setEdgePolarity(edgePolarity);
            motion=std::make_unique<SphereMotion>(*geometry,seed,seedRadius);
            lastObserved=motion->projection();
            if(video){writer.open((fs::path(output)/"annotated.avi").string(),cv::VideoWriter::fourcc('M','J','P','G'),fps,frame.size());if(!writer.isOpened())throw std::runtime_error("Cannot create sphere preview");}
        }
        if(!motion->predict(stamp.dt)){missed=10;sinceReset=0;}
        auto predicted=missed>=10?lastObserved:motion->projection();
        auto matchStart=Clock::now();double pixelSigma=std::min(40.,motion->positionSigma()*2000);
        auto peak=front.match(predicted.ellipseCenter,predicted.areaRadius,missed,pixelSigma);double matchMs=elapsed(matchStart);
        auto edgeCenter=predicted.ellipseCenter;
        bool templateUsed=peak.score>.82&&(missed>=10||cv::norm(peak.center-edgeCenter)<std::max(15.,predicted.areaRadius*.6));
        if(templateUsed)edgeCenter=peak.center;
        auto edgeStart=Clock::now();SphereEdgeAssociation association;std::vector<ArcEdge> edges;
        double band=std::clamp(predicted.areaRadius*.35+missed*.5,8.,28.);
        if(consensusEdges){association=front.associateSphere(edgeCenter,predicted.areaRadius,band,geometry->cameraMatrix(),geometry->ballRadius(),motion->cameraPosition(),unsigned(index),diagnostics);edges=association.points;}
        else edges=front.edges(edgeCenter,predicted.areaRadius,band,peak.score>.9,localEdges);
        double edgeMs=elapsed(edgeStart);
        auto updateStart=Clock::now();bool reacquired=missed>=10&&((peak.score>.85&&edges.size()>80)||association.accepted);
        if(reacquired){auto seedProjection=association.accepted?geometry->projectCamera(association.cameraCenter):predicted;
            motion=std::make_unique<SphereMotion>(*geometry,association.accepted?seedProjection.ellipseCenter:edgeCenter,seedProjection.areaRadius);sinceReset=0;}
        auto update=motion->update(edges);
        if(update.accepted){++acceptedCount;missed=0;lastObserved=motion->projection();}else ++missed;
        auto projection=motion->projection();auto p=motion->position(),v=motion->velocity(),a=motion->acceleration();auto c=motion->cameraPosition();
        auto cameraV=motion->cameraVelocity(),cameraA=motion->cameraAcceleration();
        bool valid=sinceReset>=8&&missed<=5&&motion->positionSigma()<.005;
        double nan=std::numeric_limits<double>::quiet_NaN();cv::Point2d next(nan,nan),nextPixel(nan,nan);cv::Vec3d nextCamera(nan,nan,nan);bool nextValid=valid;
        try{next=motion->forecast(stamp.horizon);nextCamera=motion->cameraForecast(stamp.horizon);nextPixel=motion->forecastProjection(stamp.horizon).centerProjection;}catch(const std::exception&){nextValid=false;}
        double speed=cv::norm(v),heading=valid&&speed>.005?std::atan2(v.y,v.x)*180/CV_PI:nan;
        double updateMs=elapsed(updateStart),ms=elapsed(begin),ready=elapsed(iterationStart);if(index==0)startup=elapsed(appStart);
        if(consensusEdges){associationTrace<<index<<','<<association.candidateCount<<','<<association.validHypotheses<<','<<association.support<<','<<association.alternativeSupport
            <<','<<association.densityRatio<<','<<association.ambiguous<<','<<association.accepted<<'\n';
            if(diagnostics)for(auto p:association.candidates)candidateTrace<<index<<','<<p.ray<<','<<p.edge.x<<','<<p.edge.y<<','<<p.edge.strength<<','<<p.edge.normalAlignment<<'\n';}
        if(diagnostics){auto covariance=motion->cameraPositionCovariance();
            diagnosticTrace<<index<<','<<predicted.centerProjection.x<<','<<predicted.centerProjection.y<<','<<predicted.ellipseCenter.x<<','<<predicted.ellipseCenter.y<<','<<predicted.areaRadius
                <<','<<peak.center.x<<','<<peak.center.y<<','<<peak.score<<','<<templateUsed<<','<<edgeCenter.x<<','<<edgeCenter.y
                <<','<<covariance.at<double>(0,0)<<','<<covariance.at<double>(0,1)<<','<<covariance.at<double>(0,2)
                <<','<<covariance.at<double>(1,1)<<','<<covariance.at<double>(1,2)<<','<<covariance.at<double>(2,2)<<'\n';
            for(auto e:edges)edgeTrace<<index<<','<<e.x<<','<<e.y<<','<<e.strength<<','<<e.normalAlignment<<'\n';
        }
        std::string mode=update.accepted?(reacquired?"reacquired":"sphere_observation"):missed<=5?"prediction_only":"lost";
        auto visualStart=Clock::now();
        if(video){auto preview=front.previewBgr();
            if(update.accepted){for(auto e:edges)cv::circle(preview,{cvRound(e.x),cvRound(e.y)},1,{50,200,50},-1);cv::ellipse(preview,projection.ellipse,{70,180,70},1,cv::LINE_AA);}
            if(missed<=5){cv::drawMarker(preview,projection.ellipseCenter,{230,200,40},cv::MARKER_CROSS,7,1);cv::drawMarker(preview,projection.centerProjection,{0,230,255},cv::MARKER_CROSS,11,2);}
            if(nextValid)cv::drawMarker(preview,nextPixel,{230,60,230},cv::MARKER_TILTED_CROSS,11,2);
            cv::rectangle(preview,{0,0,preview.cols,115},{15,20,25},cv::FILLED);
            std::ostringstream line;line<<"SPHERE EXPERIMENT | "<<index<<" | "<<mode<<" | "<<std::fixed<<std::setprecision(2)<<ms<<" ms";
            cv::putText(preview,line.str(),{10,23},cv::FONT_HERSHEY_SIMPLEX,.48,{240,240,240},1,cv::LINE_AA);
            cv::putText(preview,"YELLOW sphere-center projection | CYAN ellipse center | MAGENTA prediction",{10,47},cv::FONT_HERSHEY_SIMPLEX,.43,{230,230,230},1,cv::LINE_AA);
            std::ostringstream state;state<<(geometry->placeholder()?"ASSUMED GEOMETRY":"DECLARED CALIBRATED")<<std::fixed<<std::setprecision(3)<<" | X "<<p.x<<" Y "<<p.y<<" m | speed "<<speed<<" m/s";
            cv::putText(preview,state.str(),{10,72},cv::FONT_HERSHEY_SIMPLEX,.43,{80,190,255},1,cv::LINE_AA);
            std::ostringstream depth;depth<<std::fixed<<std::setprecision(3)<<"Zc "<<c[2]<<" m | range "<<cv::norm(c)<<" m | angle "<<std::setprecision(1)<<std::atan2(std::hypot(c[0],c[1]),c[2])*180/CV_PI<<" deg | "<<(valid?"STATE VALID":"WARMUP/INVALID");
            cv::putText(preview,depth.str(),{10,97},cv::FONT_HERSHEY_SIMPLEX,.43,{230,230,230},1,cv::LINE_AA);
            writer.write(preview);if(index==0||index==60||index==90||index==120)cv::imwrite((fs::path(output)/("frame_"+std::to_string(index)+".png")).string(),preview);}
        double visualMs=video?elapsed(visualStart):0,iteration=elapsed(iterationStart);
        trace<<index<<','<<stamp.time<<','<<mode<<','<<update.accepted<<','<<valid<<','<<nextValid<<','<<geometry->placeholder()<<','<<geometry->synthetic()
             <<','<<projection.centerProjection.x<<','<<projection.centerProjection.y<<','<<projection.ellipseCenter.x<<','<<projection.ellipseCenter.y<<','<<projection.areaRadius<<','<<projection.majorRadius
             <<','<<edges.size()<<','<<update.inliers<<','<<update.spanDegrees<<','<<update.rms<<','<<update.condition<<','<<p.x<<','<<p.y<<','<<v.x<<','<<v.y<<','<<a.x<<','<<a.y<<','<<speed<<','<<heading
             <<','<<motion->positionSigma()<<','<<motion->velocitySigma()<<','<<motion->accelerationSigma()<<','<<c[0]<<','<<c[1]<<','<<c[2]<<','<<cv::norm(c)<<','<<std::atan2(std::hypot(c[0],c[1]),c[2])*180/CV_PI
             <<','<<next.x<<','<<next.y<<','<<nextPixel.x<<','<<nextPixel.y<<','<<stamp.time+stamp.horizon<<','<<stamp.dt<<','<<stamp.frameId<<','<<stamp.droppedBefore<<','<<stamp.exposureMapped
             <<','<<preprocess<<','<<matchMs<<','<<edgeMs<<','<<updateMs<<','<<ms<<','<<decode<<','<<ready<<','<<iteration<<','<<visualMs<<',';
        if(stamp.hardware)trace<<stamp.ticks;
        trace<<','<<stamp.eventRelative<<','<<stamp.source<<','<<stamp.reference<<','<<stamp.synthetic
             <<','<<(geometry->cameraXYZ()?"camera_xyz":"plane")<<','<<geometry->normalOffset(c)
             <<','<<cameraV[0]<<','<<cameraV[1]<<','<<cameraV[2]<<','<<cameraA[0]<<','<<cameraA[1]<<','<<cameraA[2]
             <<','<<nextCamera[0]<<','<<nextCamera[1]<<','<<nextCamera[2]<<','<<cv::norm(cameraV)<<'\n';
        if(index>=30){algorithmTimes.push_back(ms);readyTimes.push_back(ready);iterationTimes.push_back(iteration);}++index;++sinceReset;
    }
    if(!index)throw std::runtime_error("Empty input or stopped before first frame");timebase.finish(index,index<limit&&!stopped);
    std::ofstream summary(fs::path(output)/"summary.json");summary<<std::setprecision(10)<<"{\"status\":\"success\",\"frames\":"<<index<<",\"accepted\":"<<acceptedCount<<",\"experimental\":true,\"stopped_by_request\":"<<(stopped?"true":"false")<<",\"video_rewinds\":"<<std::min(loop,repeats-1)<<",\"sphere_model\":"<<geometry->metadataJson()<<",\"timing_model\":"<<timebase.metadataJson()<<",\"first_result_since_main_ms\":"<<startup<<",\"warmup_frames\":30,\"algorithm_ms\":";stats(summary,algorithmTimes);summary<<",\"result_ready_ms\":";stats(summary,readyTimes);summary<<",\"iteration_ms\":";stats(summary,iterationTimes);summary<<",\"latency_scope\":\"PC replay wall time; excludes real exposure, FPGA and transport; iteration excludes CSV emission\"}\n";
    std::cout<<"SPHERE frames="<<index<<" accepted="<<acceptedCount<<" output="<<output<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
