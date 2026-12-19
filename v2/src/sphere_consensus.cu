#include "gpu_front.hpp"
#include "sphere_consensus_math.cuh"
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
constexpr int Rays=128,Keep=8,Hypotheses=4096;
constexpr float Tolerance=.75f;
struct Candidate {ArcEdge edge;float nx,ny;};
struct Model {float x,y,z,u,v,r,cost;int support,valid;};
struct Calibration {float k[9],inv[9],R,cx,cy,r,band,pred[3];};
void check(cudaError_t value){if(value!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(value));}
template<class T> __device__ float pixel(const T* data,size_t step,int w,int h,float x,float y){
    int ix=int(floorf(x)),iy=int(floorf(y));if(ix<0||iy<0||ix+1>=w||iy+1>=h)return 0;
    const T* a=reinterpret_cast<const T*>(reinterpret_cast<const char*>(data)+size_t(iy)*step);
    const T* b=reinterpret_cast<const T*>(reinterpret_cast<const char*>(data)+size_t(iy+1)*step);
    float u=x-ix,v=y-iy;return (1-v)*((1-u)*a[ix]+u*a[ix+1])+v*((1-u)*b[ix]+u*b[ix+1]);
}
__device__ float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ float3 mul(float3 a,float s){return make_float3(a.x*s,a.y*s,a.z*s);}
__device__ float3 sub(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ float3 cross(float3 a,float3 b){return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ float3 ray(const Calibration& c,float x,float y){return make_float3(c.inv[0]*x+c.inv[1]*y+c.inv[2],c.inv[3]*x+c.inv[4]*y+c.inv[5],c.inv[6]*x+c.inv[7]*y+c.inv[8]);}
__device__ unsigned random(unsigned& state){state^=state>>16;state*=0x7feb352du;state^=state>>15;state*=0x846ca68bu;state^=state>>16;return state;}

__global__ void candidatesKernel(const unsigned char* gray,size_t gs,const float* gx,size_t xs,const float* gy,size_t ys,
    int w,int h,Calibration c,Candidate* output,int* counts){
    int id=threadIdx.x;float angle=id*6.28318530718f/Rays,dx=cosf(angle),dy=sinf(angle);
    Candidate list[Keep]{};float positions[Keep]{};int n=0;float step=.35f,begin=fmaxf(2,c.r-c.band),end=c.r+c.band;
    auto g=[&](float r){return pixel(gx,xs,w,h,c.cx+dx*r,c.cy+dy*r)*dx+pixel(gy,ys,w,h,c.cx+dx*r,c.cy+dy*r)*dy;};
    for(float r=begin+step;r<end-step;r+=step){
        float m=fabsf(g(r)),l=fabsf(g(r-step)),u=fabsf(g(r+step));if(m<1.8f||m<l||m<u)continue;
        float xx=pixel(gx,xs,w,h,c.cx+dx*r,c.cy+dy*r),yy=pixel(gy,ys,w,h,c.cx+dx*r,c.cy+dy*r);
        float norm=sqrtf(xx*xx+yy*yy),alignment=m/fmaxf(1e-6f,norm);if(alignment<.8f)continue;
        float rr=r,den=l-2*m+u;if(den<-.001f)rr+=fminf(.5f,fmaxf(-.5f,.5f*(l-u)/den))*step;
        float inside=pixel(gray,gs,w,h,c.cx+dx*(rr-1.2f),c.cy+dy*(rr-1.2f));
        float outside=pixel(gray,gs,w,h,c.cx+dx*(rr+1.2f),c.cy+dy*(rr+1.2f));
        if(fabsf(inside-outside)<fmaxf(4.f,.8f*m))continue;
        Candidate value{};value.edge={c.cx+dx*rr,c.cy+dy*rr,m,alignment,1};value.nx=xx/norm;value.ny=yy/norm;
        int close=-1;for(int j=0;j<n;++j)if(fabsf(positions[j]-rr)<.9f){close=j;break;}
        if(close>=0){if(m>list[close].edge.strength){list[close]=value;positions[close]=rr;}continue;}
        if(n<Keep){list[n]=value;positions[n++]=rr;}
        else{int weakest=0;for(int j=1;j<Keep;++j)if(list[j].edge.strength<list[weakest].edge.strength)weakest=j;
            if(m>list[weakest].edge.strength){list[weakest]=value;positions[weakest]=rr;}}
    }
    counts[id]=n;for(int j=0;j<Keep;++j)output[id*Keep+j]=list[j];
}

__device__ bool describe(float3 p,Calibration c,Model& model){
    float d=p.z*p.z-c.R*c.R,beta=dot(p,p)-c.R*c.R;if(p.z<=1.01f*c.R||d<=0||beta<=0)return false;
    model.x=p.x;model.y=p.y;model.z=p.z;
    model.u=(c.k[0]*p.x+c.k[1]*p.y)*p.z/d+c.k[2];model.v=(c.k[3]*p.x+c.k[4]*p.y)*p.z/d+c.k[5];
    model.r=sqrtf(fabsf(c.k[0]*c.k[4]-c.k[1]*c.k[3]))*c.R*sqrtf(sqrtf(beta))/(sqrtf(d)*sqrtf(sqrtf(d)));
    return isfinite(model.r)&&model.r>.55f*c.r&&model.r<1.8f*c.r&&hypotf(model.u-c.cx,model.v-c.cy)<fmaxf(12.f,c.r*.4f);
}
__device__ bool hypothesis(int index,const Candidate* values,const int* counts,Calibration c,unsigned seed,Model& model){
    if(index==0)return describe(make_float3(c.pred[0],c.pred[1],c.pred[2]),c,model);
    unsigned state=seed+unsigned(index)*2654435761u+258u;int ids[3];
    for(int attempt=0;attempt<16;++attempt){
        for(int j=0;j<3;++j)ids[j]=random(state)%Rays;
        bool good=true;
        for(int j=0;j<3;++j){if(!counts[ids[j]])good=false;
            for(int k=0;k<j;++k){int gap=abs(ids[j]-ids[k]);gap=min(gap,Rays-gap);if(gap<16)good=false;}}
        if(!good)continue;
        float3 rays[3];for(int j=0;j<3;++j){auto e=values[ids[j]*Keep+random(state)%counts[ids[j]]].edge;
            auto q=ray(c,e.x,e.y);rays[j]=mul(q,rsqrtf(dot(q,q)));}
        // Tangent unit rays satisfy C.d_i = sqrt(C.C-R^2). Their differences are orthogonal to C.
        float3 position;if(!aim_sphere::centreFromUnitTangents(rays[0],rays[1],rays[2],c.R,position))continue;
        if(describe(position,c,model))return true;
    }
    return false;
}
__device__ int matchRay(int id,const Candidate* values,const int* counts,Calibration c,const Model& model,float& error){
    auto p=make_float3(model.x,model.y,model.z);float beta=dot(p,p)-c.R*c.R;int best=-1;error=Tolerance;
    for(int j=0;j<counts[id];++j){const auto& a=values[id*Keep+j];auto q=ray(c,a.edge.x,a.edge.y);float cr=dot(p,q);
        auto b=sub(mul(q,beta),mul(p,cr));float gx=2*(b.x*c.inv[0]+b.y*c.inv[3]+b.z*c.inv[6]);
        float gy=2*(b.x*c.inv[1]+b.y*c.inv[4]+b.z*c.inv[7]);float length=hypotf(gx,gy);if(length<1e-12f)continue;
        if(fabsf(a.nx*gx+a.ny*gy)/length<.85f)continue;
        float e=fabsf((beta*dot(q,q)-cr*cr)/length);if(e<error){error=e;best=j;}
    }
    return best;
}
__global__ void scoreKernel(const Candidate* values,const int* counts,Calibration c,unsigned seed,Model* models){
    __shared__ Model model;__shared__ int support[Rays];__shared__ float cost[Rays];int id=threadIdx.x;
    if(id==0){model=Model{};model.valid=hypothesis(blockIdx.x,values,counts,c,seed,model);}__syncthreads();
    float error=Tolerance;int selected=model.valid?matchRay(id,values,counts,c,model,error):-1;
    support[id]=selected>=0;cost[id]=selected>=0?error*error:0;__syncthreads();
    for(int step=Rays/2;step;step/=2){if(id<step){support[id]+=support[id+step];cost[id]+=cost[id+step];}__syncthreads();}
    if(id==0){model.support=support[0];model.cost=cost[0];models[blockIdx.x]=model;}
}
__global__ void selectKernel(const Candidate* values,const int* counts,Calibration c,Model model,ArcEdge* output){
    int id=threadIdx.x;float error;int j=matchRay(id,values,counts,c,model,error);
    output[id]=j<0?ArcEdge{}:values[id*Keep+j].edge;
}
struct Buffers {
    Candidate *values=nullptr,*hostValues=nullptr;int *counts=nullptr,*hostCounts=nullptr;Model *models=nullptr,*hostModels=nullptr;
    ArcEdge *selected=nullptr,*hostSelected=nullptr;
    Buffers(){check(cudaMalloc(&values,Rays*Keep*sizeof(Candidate)));check(cudaMallocHost(&hostValues,Rays*Keep*sizeof(Candidate)));
        check(cudaMalloc(&counts,Rays*sizeof(int)));check(cudaMallocHost(&hostCounts,Rays*sizeof(int)));
        check(cudaMalloc(&models,Hypotheses*sizeof(Model)));check(cudaMallocHost(&hostModels,Hypotheses*sizeof(Model)));
        check(cudaMalloc(&selected,Rays*sizeof(ArcEdge)));check(cudaMallocHost(&hostSelected,Rays*sizeof(ArcEdge)));}
    ~Buffers(){cudaFree(values);cudaFreeHost(hostValues);cudaFree(counts);cudaFreeHost(hostCounts);cudaFree(models);cudaFreeHost(hostModels);cudaFree(selected);cudaFreeHost(hostSelected);}
};
}

SphereEdgeAssociation GpuFront::associateSphere(cv::Point2d center,double radius,double band,const cv::Matx33d& k,
    double ballRadius,cv::Vec3d predicted,unsigned seed,bool diagnostics){
    static thread_local Buffers b;Calibration c{};auto inv=k.inv();
    for(int i=0;i<9;++i){c.k[i]=float(k.val[i]);c.inv[i]=float(inv.val[i]);}
    c.R=float(ballRadius);c.cx=float(center.x);c.cy=float(center.y);c.r=float(radius);c.band=float(band);
    for(int i=0;i<3;++i)c.pred[i]=float(predicted[i]);auto stream=cv::cuda::StreamAccessor::getStream(stream_);
    candidatesKernel<<<1,Rays,0,stream>>>(gray_.ptr<unsigned char>(),gray_.step,gx_.ptr<float>(),gx_.step,gy_.ptr<float>(),gy_.step,
        gray_.cols,gray_.rows,c,b.values,b.counts);check(cudaGetLastError());
    scoreKernel<<<Hypotheses,Rays,0,stream>>>(b.values,b.counts,c,seed,b.models);check(cudaGetLastError());
    check(cudaMemcpyAsync(b.hostCounts,b.counts,Rays*sizeof(int),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(b.hostModels,b.models,Hypotheses*sizeof(Model),cudaMemcpyDeviceToHost,stream));
    if(diagnostics)check(cudaMemcpyAsync(b.hostValues,b.values,Rays*Keep*sizeof(Candidate),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));SphereEdgeAssociation result;int winner=-1;
    for(int i=0;i<Rays;++i){result.candidateCount+=b.hostCounts[i];if(diagnostics)for(int j=0;j<b.hostCounts[i];++j)result.candidates.push_back({b.hostValues[i*Keep+j].edge,i});}
    auto better=[](const Model& a,const Model& b){return a.support>b.support||(a.support==b.support&&a.cost<b.cost);};
    for(int i=0;i<Hypotheses;++i)if(b.hostModels[i].valid){++result.validHypotheses;if(winner<0||better(b.hostModels[i],b.hostModels[winner]))winner=i;}
    if(winner<0)return result;auto model=b.hostModels[winner];result.support=model.support;result.cameraCenter={model.x,model.y,model.z};
    for(int i=0;i<Hypotheses;++i){auto a=b.hostModels[i];if(!a.valid)continue;
        if(std::hypot(a.u-model.u,a.v-model.v)>2||std::abs(a.r-model.r)>1)result.alternativeSupport=std::max(result.alternativeSupport,a.support);}
    result.ambiguous=result.alternativeSupport>=result.support-6;
    double randomSupport=std::min(1.,result.candidateCount*2.*Tolerance/(Rays*2.*band))*Rays;
    result.densityRatio=result.support/std::max(1.,randomSupport);
    if(result.support<80||result.ambiguous||result.densityRatio<2)return result;
    selectKernel<<<1,Rays,0,stream>>>(b.values,b.counts,c,model,b.selected);check(cudaGetLastError());
    check(cudaMemcpyAsync(b.hostSelected,b.selected,Rays*sizeof(ArcEdge),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
    for(int i=0;i<Rays;++i)if(b.hostSelected[i].valid)result.points.push_back(b.hostSelected[i]);result.accepted=true;return result;
}
