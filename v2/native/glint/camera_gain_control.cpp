#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <sstream>
#include <string>
#include "ax_isp_3a_api.h"
#include "ax_isp_version.h"
template<class T>struct Guard {T data;unsigned char fence[256];};
template<class T>bool guarded(const Guard<T>& g){for(auto v:g.fence)if(v!=0xA5)return false;return true;}
static void setting(std::ostream& o,const AX_ISP_IQ_EXP_SETTING_T& e){
 o<<"{\"analog_gain\":"<<e.nAGain<<",\"sensor_digital_gain\":"<<e.nDgain<<",\"isp_gain\":"<<e.nIspGain<<",\"sensor_total_analog_gain\":"<<e.nSnsTotalAGain<<",\"system_total_gain\":"<<e.nSysTotalGain<<",\"shutter_us\":"<<e.nShutter<<",\"hcg_lcg\":"<<unsigned(e.nHcgLcg)<<"}";
}
extern "C" int aim_gain_read(unsigned char pipe,char* out,size_t capacity){
 if(!out||capacity<4096)return -1;
 void* lib=dlopen("/opt/lib/libax_ae.so",RTLD_LAZY|RTLD_NOLOAD);if(!lib){std::snprintf(out,capacity,"{\"error\":\"AE library not already loaded\"}");return -2;}
 auto getp=(AX_S32(*)(AX_U8,AX_ISP_IQ_AE_PARAM_T*))dlsym(lib,"AX_ISP_IQ_GetAeParam");
 auto gets=(AX_S32(*)(AX_U8,AX_ISP_IQ_AE_STATUS_T*))dlsym(lib,"AX_ISP_IQ_GetAeStatus");
 auto geth=(AX_S32(*)(AX_U8,AX_ISP_IQ_EXP_HW_LIMIT_T*))dlsym(lib,"AX_ISP_IQ_GetAeHwLimit");
 if(!getp||!gets||!geth){dlclose(lib);return -3;}
 Guard<AX_ISP_IQ_AE_PARAM_T> p{};Guard<AX_ISP_IQ_AE_STATUS_T> s{};Guard<AX_ISP_IQ_EXP_HW_LIMIT_T> h{};
 std::memset(p.fence,0xA5,256);std::memset(s.fence,0xA5,256);std::memset(h.fence,0xA5,256);
 auto rp=getp(pipe,&p.data);auto rs=gets(pipe,&s.data);auto rh=geth(pipe,&h.data);
 bool intact=guarded(p)&&guarded(s)&&guarded(h);
 std::ostringstream o;o<<"{\"schema_version\":\""<<ISP_VERSION<<"\",\"pipe\":"<<unsigned(pipe)<<",\"param_size\":"<<sizeof(p.data)<<",\"status_size\":"<<sizeof(s.data)<<",\"limit_size\":"<<sizeof(h.data)<<",\"guard_intact\":"<<(intact?"true":"false")<<",\"rc_param\":"<<rp<<",\"rc_status\":"<<rs<<",\"rc_limit\":"<<rh;
 if(intact&&rp==0){o<<",\"ae_enabled\":"<<unsigned(p.data.nEnable)<<",\"manual_config\":";setting(o,p.data.tExpManual);}
 if(intact&&rs==0){o<<",\"exposure_status\":";setting(o,s.data.tExpStatus);o<<",\"ae_status\":{\"mean_luma\":"<<s.data.tAlgStatus.nMeanLuma<<",\"weighted_mean_luma\":"<<s.data.tAlgStatus.nWeightedMeanLuma<<",\"fps_fixed\":"<<s.data.tAlgStatus.nFps<<",\"stable\":"<<unsigned(s.data.tAlgStatus.nAeStable)<<"}";}
 if(intact&&rh==0){const auto& a=h.data;o<<",\"hardware_limits\":{\"gain_mode\":"<<unsigned(a.nGainMode)<<",\"dcg_supported\":"<<unsigned(a.nDcgEn)<<",\"dcg_ratio\":"<<a.nDcgRatio<<",\"total_min\":"<<a.nTotalGainMin<<",\"total_max\":"<<a.nTotalGainMax<<",\"analog_min\":"<<a.tSnsAgainLimit.nMin<<",\"analog_max\":"<<a.tSnsAgainLimit.nMax<<",\"digital_min\":"<<a.tSnsDgainLimit.nMin<<",\"digital_max\":"<<a.tSnsDgainLimit.nMax<<",\"isp_min\":"<<a.tIspDgainLimit.nMin<<",\"isp_max\":"<<a.tIspDgainLimit.nMax<<"}";}
 o<<"}";auto text=o.str();dlclose(lib);if(text.size()+1>capacity)return -4;std::memcpy(out,text.c_str(),text.size()+1);return intact?0:-5;
}

struct GainContext { AX_ISP_IQ_AE_PARAM_T original{}; bool saved=false; bool dirty=false; unsigned char pipe=0; };
extern "C" int aim_camera_gain_abi(){return 1;}
extern "C" const char* aim_camera_gain_schema(){return ISP_VERSION;}
extern "C" void* aim_camera_gain_create(){try{return new GainContext;}catch(...){return nullptr;}}
extern "C" int aim_camera_gain_begin(void* handle,unsigned char pipe,int target){
 auto* c=static_cast<GainContext*>(handle);if(!c||c->saved||target!=1024)return -101;
 void* lib=dlopen("/opt/lib/libax_ae.so",RTLD_LAZY|RTLD_NOLOAD);if(!lib)return -102;
 auto get=(AX_S32(*)(AX_U8,AX_ISP_IQ_AE_PARAM_T*))dlsym(lib,"AX_ISP_IQ_GetAeParam");
 auto set=(AX_S32(*)(AX_U8,AX_ISP_IQ_AE_PARAM_T*))dlsym(lib,"AX_ISP_IQ_SetAeParam");
 if(!get||!set){dlclose(lib);return -103;}
 Guard<AX_ISP_IQ_AE_PARAM_T> p{};std::memset(p.fence,0xA5,256);int rc=get(pipe,&p.data);
 if(rc!=0||!guarded(p)){dlclose(lib);return -104;}
 const auto& e=p.data.tExpManual;
 if(p.data.nEnable||e.nAGain!=1024||e.nDgain!=1024||e.nSnsTotalAGain!=1024||!e.nShutter||e.nShutter>=1000000){dlclose(lib);return -105;}
 c->original=p.data;c->saved=true;c->dirty=true;c->pipe=pipe;
 if(e.nIspGain==1024&&e.nSysTotalGain==1024){c->dirty=false;dlclose(lib);return 0;}
 p.data.tExpManual.nIspGain=1024;p.data.tExpManual.nSysTotalGain=1024;
 // AX620E reports truncated microseconds; validate the actual shutter after write.
 p.data.tExpManual.nShutter=c->original.tExpManual.nShutter+1;
 rc=set(pipe,&p.data);dlclose(lib);return rc;
}
extern "C" int aim_camera_gain_restore(void* handle){
 auto* c=static_cast<GainContext*>(handle);if(!c)return -111;if(!c->saved||!c->dirty)return 1;
 void* lib=dlopen("/opt/lib/libax_ae.so",RTLD_LAZY|RTLD_NOLOAD);if(!lib)return -112;
 auto set=(AX_S32(*)(AX_U8,AX_ISP_IQ_AE_PARAM_T*))dlsym(lib,"AX_ISP_IQ_SetAeParam");
 if(!set){dlclose(lib);return -113;}
 auto p=c->original;p.tExpManual.nShutter=c->original.tExpManual.nShutter+1;
 int rc=set(c->pipe,&p);if(rc==0)c->dirty=false;dlclose(lib);return rc;
}
extern "C" void aim_camera_gain_destroy(void* handle){delete static_cast<GainContext*>(handle);}
