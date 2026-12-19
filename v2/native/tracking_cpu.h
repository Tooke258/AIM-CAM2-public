#pragma once
#if defined(_WIN32)
#if defined(AIM_TRACKING_CPU_BUILD)
#define AIM_API extern "C" __declspec(dllexport)
#else
#define AIM_API extern "C" __declspec(dllimport)
#endif
#else
#define AIM_API extern "C" __attribute__((visibility("default")))
#endif

struct AimCandidate {
    double x,y,r,coverage,p95,condition,score,gap,final_condition;
    int sectors;
};
struct AimResult {
    int code,count;
    double milliseconds,spread;
    AimCandidate candidates[8];
};
struct AimReference {
    int valid,interval_count; // -1 means all x_coverage; 0 means no supported interval.
    double top[3],bottom[3],x_coverage[2];
    const double* intervals; // borrowed [count,2], only for this call.
};
struct AimScale {
    double median[2],bounds[4],x_coverage[2]; // bounds: low0,high0,low1,high1.
    int adaptive_radius,seed_lattice,outward;
};
struct AimFrameResult {
    int code,family,circle_attempts,ellipse_attempts;
    double x,y,diameter0,diameter1,angle_deg,score,spread;
    double radius,coverage,p95,condition,gap,final_condition,unit_scale,contrast,normal_condition;
    double milliseconds;
};
AIM_API int aim_tracking_abi_version();
AIM_API int aim_tracking_result_size();
AIM_API int aim_tracking_frame_result_size();
AIM_API const char* aim_tracking_opencv_version();
AIM_API void aim_tracking_set_threads(int count);
AIM_API int aim_tracking_circle(const unsigned char*,int,int,int,double,double,int,int,double,double,
    int,int,const float*,const float*,AimResult*);
AIM_API int aim_tracking_circle_strength(const unsigned char*,int,int,int,double,double,int,int,double,double,
    int,int,const float*,const float*,AimResult*,float);
AIM_API int aim_tracking_circle_profile(const unsigned char*,int,int,int,double,double,int,int,double,double,
    int,int,const float*,const float*,AimResult*,float,int,int,int);
AIM_API int aim_tracking_circle_profile_v2(const unsigned char*,int,int,int,double,double,int,int,double,double,
    int,int,const float*,const float*,AimResult*,float,int,int,int,int);
AIM_API int aim_tracking_frame(const unsigned char*,int,int,int,double,double,
    const AimReference*,const AimScale*,const float*,const float*,AimFrameResult*);
