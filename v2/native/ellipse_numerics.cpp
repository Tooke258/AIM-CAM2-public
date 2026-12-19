// Numerical hot loops only. Filtering, remap and AMS remain in Python OpenCV.
// No OpenCV ABI crosses this interface; all buffers are borrowed for one call.
#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
namespace { constexpr int N=128,M=21; }
API int aim_ellipse_numerics_abi(){return 1;}
API int aim_ellipse_maps(const double* state,const float* ct,const float* st,
                        double* boundary,float* mx,float* my){
    if(!state||!ct||!st||!boundary||!mx||!my)return -1;
    for(int k=0;k<5;++k)if(!std::isfinite(state[k]))return -1;
    const double x=state[0],y=state[1],a=state[2],b=state[3];
    if(a<=0||b<=0)return -1;
    const double co=std::cos(state[4]),si=std::sin(state[4]);
    for(int i=0;i<N;++i){
        double bx=x+(a*ct[i])*co-(b*st[i])*si;
        double by=y+(a*ct[i])*si+(b*st[i])*co;
        double nx=(ct[i]/a)*co-(st[i]/b)*si;
        double ny=(ct[i]/a)*si+(st[i]/b)*co;
        double scale=std::hypot(nx,ny);nx/=scale;ny/=scale;
        boundary[i]=bx;boundary[N+i]=by;boundary[2*N+i]=nx;boundary[3*N+i]=ny;
        for(int j=0;j<M;++j){
            double offset=-2.5+j*.25;
            mx[i*M+j]=float(bx+nx*offset);my[i*M+j]=float(by+ny*offset);
        }
    }
    return 0;
}
API int aim_ellipse_select(const double* boundary,const float* a,const float* b,
                          double* points,int32_t* ids){
    if(!boundary||!a||!b||!points||!ids)return -1;
    int count=0;
    for(int i=0;i<N;++i){
        double nx=boundary[2*N+i],ny=boundary[3*N+i],strength[M],alignment[M];
        for(int j=0;j<M;++j){
            float gx=a[i*M+j],gy=b[i*M+j];
            strength[j]=double(gx)*nx+double(gy)*ny;
            alignment[j]=strength[j]/std::max(std::hypot(gx,gy),1.f);
        }
        double cost=1e6;int selected=-1;
        for(int j=1;j<M-1;++j){
            double at=strength[j];
            if(at>=strength[j-1]&&at>strength[j+1]&&at>=28&&alignment[j]>=.8){
                double candidate=std::abs(-2.5+j*.25)+double(.001f)/(at+1);
                if(candidate<cost){cost=candidate;selected=j;}
            }
        }
        if(selected<0)continue;
        double before=strength[selected-1],at=strength[selected],after=strength[selected+1];
        double denominator=before-2*at+after;
        float shift=std::abs(denominator)>1e-6?float(.5*(before-after)/denominator):0.f;
        float offset=float(-2.5+selected*.25)+std::clamp(shift,-.5f,.5f)*.25f;
        points[2*count]=boundary[i]+nx*offset;points[2*count+1]=boundary[N+i]+ny*offset;
        ids[count++]=i;
    }
    return count;
}
API int aim_ellipse_residual(const double* points,int count,const double* state,double* output){
    if(!state||count<0||(!points&&count)||(!output&&count))return -1;
    for(int k=0;k<5;++k)if(!std::isfinite(state[k]))return -1;
    const double x=state[0],y=state[1],a=state[2],b=state[3];
    if(a<=0||b<=0)return -1;
    const double co=std::cos(state[4]),si=std::sin(state[4]);
    for(int i=0;i<count;++i){
        double qx=points[2*i]-x,qy=points[2*i+1]-y;
        double px=qx*co+qy*si,py=-qx*si+qy*co,t=std::atan2(py/b,px/a);
        for(int j=0;j<4;++j){
            double c=std::cos(t),s=std::sin(t),ex=a*c,ey=b*s,dx=-a*s,dy=b*c;
            double numerator=(ex-px)*dx+(ey-py)*dy;
            double denominator=dx*dx+dy*dy-(ex-px)*ex-(ey-py)*ey;
            double shift=std::abs(denominator)>1e-9?numerator/denominator:0.;
            t-=std::clamp(shift,-.3,.3);
        }
        output[i]=std::hypot(a*std::cos(t)-px,b*std::sin(t)-py);
    }
    return 0;
}
