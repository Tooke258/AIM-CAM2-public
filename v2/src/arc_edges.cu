#include "gpu_front.hpp"
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <cuda_runtime.h>
#include <stdexcept>
#include <algorithm>

static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> __device__ float bilinear(const T* data,size_t step,int width,int height,float x,float y){
    int ix=int(floorf(x)),iy=int(floorf(y));if(ix<0||iy<0||ix+1>=width||iy+1>=height)return 0;
    const T* a=reinterpret_cast<const T*>(reinterpret_cast<const char*>(data)+size_t(iy)*step);
    const T* b=reinterpret_cast<const T*>(reinterpret_cast<const char*>(data)+size_t(iy+1)*step);
    float u=x-ix,v=y-iy;return (1-v)*((1-u)*a[ix]+u*a[ix+1])+v*((1-u)*b[ix]+u*b[ix+1]);
}
__global__ void radial(const unsigned char* gray,size_t gs,const float* gx,size_t xs,const float* gy,size_t ys,
                       int width,int height,float cx,float cy,float radius,float band,float polarity,bool adaptiveContrast,ArcEdge* output){
    int ray=threadIdx.x;if(ray>=128)return;float angle=ray*6.28318530718f/128,dx=cosf(angle),dy=sinf(angle);
    ArcEdge edge{};float best=0,br=radius;
    float begin=fmaxf(2.f,radius-band),end=radius+band,step=.35f;
    for(float r=begin;r<=end;r+=step){
        float x=cx+dx*r,y=cy+dy*r;
        float xg=bilinear(gx,xs,width,height,x,y),yg=bilinear(gy,ys,width,height,x,y);
        float norm=sqrtf(xg*xg+yg*yg),g=-polarity*(xg*dx+yg*dy);
        float alignment=g/fmaxf(1e-5f,norm);
        if(g>best&&alignment>.8f){best=g;br=r;edge.normalAlignment=alignment;}
    }
    float cutoff=fmaxf(7.f,best*.22f);
    auto radialGradient=[&](float r){float x=cx+dx*r,y=cy+dy*r;return -polarity*(bilinear(gx,xs,width,height,x,y)*dx+bilinear(gy,ys,width,height,x,y)*dy);};
    for(float r=end-step;r>=begin+step;r-=step){
        float g=radialGradient(r),x=cx+dx*r,y=cy+dy*r;
        float xg=bilinear(gx,xs,width,height,x,y),yg=bilinear(gy,ys,width,height,x,y);
        float alignment=g/fmaxf(1e-5f,sqrtf(xg*xg+yg*yg));
        if(g>=cutoff&&alignment>.8f&&g>=radialGradient(r-step)&&g>=radialGradient(r+step)){br=r;best=g;edge.normalAlignment=alignment;break;}
    }
    if(best>=7.f&&br>begin+step&&br<end-step){
        auto gradient=[&](float r){float x=cx+dx*r,y=cy+dy*r;return -polarity*(bilinear(gx,xs,width,height,x,y)*dx+bilinear(gy,ys,width,height,x,y)*dy);};
        float l=gradient(br-step),m=gradient(br),h=gradient(br+step),den=l-2*m+h;
        if(den<-.001f)br+=fminf(.5f,fmaxf(-.5f,.5f*(l-h)/den))*step;
        float inner=bilinear(gray,gs,width,height,cx+dx*(br-1.2f),cy+dy*(br-1.2f));
        float outer=bilinear(gray,gs,width,height,cx+dx*(br+1.2f),cy+dy*(br+1.2f));
        // Exclude silhouette/occluder junctions without sufficient ball interior behind the edge.
        // Lower illumination support only when the full-template NCC is strong.
        // Weak/partial templates retain the original junction rejection threshold.
        float support=adaptiveContrast?fmaxf(14.f,.9f*best):45.f;
        if(polarity*(inner-outer)>support){edge.x=cx+dx*br;edge.y=cy+dy*br;edge.strength=best;edge.valid=1;}
    }
    output[ray]=edge;
}
// Experimental local association: either contrast sign, actual gradient evidence, nearest peak.
// Its narrow search conditions the observation on the predicted silhouette; it is not an independent detector.
__global__ void localRadial(const unsigned char* gray,size_t gs,const float* gx,size_t xs,const float* gy,size_t ys,
                       int width,int height,float cx,float cy,float radius,float band,ArcEdge* output){
    int ray=threadIdx.x;if(ray>=128)return;float angle=ray*6.28318530718f/128,dx=cosf(angle),dy=sinf(angle);
    ArcEdge edge{};float step=.35f,gate=fminf(band,fmaxf(3.f,radius*.06f));
    float begin=fmaxf(2.f,radius-gate),end=radius+gate,bestScore=-1e9f;
    auto gradient=[&](float r){float x=cx+dx*r,y=cy+dy*r;return bilinear(gx,xs,width,height,x,y)*dx+bilinear(gy,ys,width,height,x,y)*dy;};
    for(float r=begin+step;r<=end-step;r+=step){
        float g=gradient(r),m=fabsf(g),l=fabsf(gradient(r-step)),h=fabsf(gradient(r+step));
        if(m<1.8f||m<l||m<h)continue;
        float x=cx+dx*r,y=cy+dy*r,xg=bilinear(gx,xs,width,height,x,y),yg=bilinear(gy,ys,width,height,x,y);
        float alignment=m/fmaxf(1e-5f,sqrtf(xg*xg+yg*yg));if(alignment<.8f)continue;
        float rr=r,den=l-2*m+h;if(den<-.001f)rr+=fminf(.5f,fmaxf(-.5f,.5f*(l-h)/den))*step;
        float inner=bilinear(gray,gs,width,height,cx+dx*(rr-1.2f),cy+dy*(rr-1.2f));
        float outer=bilinear(gray,gs,width,height,cx+dx*(rr+1.2f),cy+dy*(rr+1.2f));
        if(fabsf(inner-outer)<fmaxf(4.f,.8f*m))continue;
        float score=-fabsf(rr-radius)+.1f*fminf(m,20.f)/20.f;
        if(score>bestScore){bestScore=score;edge.x=cx+dx*rr;edge.y=cy+dy*rr;edge.strength=m;edge.normalAlignment=alignment;edge.valid=1;}
    }
    output[ray]=edge;
}
// Buffers are persistent for the lifetime of this calling thread, not allocated per frame.
struct Buffers{
    ArcEdge *device=nullptr,*host=nullptr;
    Buffers(){check(cudaMalloc(&device,128*sizeof(ArcEdge)));check(cudaMallocHost(&host,128*sizeof(ArcEdge)));}
    ~Buffers(){cudaFree(device);cudaFreeHost(host);}
};
std::vector<ArcEdge> extractArcEdges(const cv::cuda::GpuMat& gray,const cv::cuda::GpuMat& gx,const cv::cuda::GpuMat& gy,
    cv::Point2d c,double radius,double band,float polarity,cv::cuda::Stream& stream,bool adaptiveContrast,bool local){
    static thread_local Buffers buffers;cudaStream_t s=cv::cuda::StreamAccessor::getStream(stream);
    if(local)localRadial<<<1,128,0,s>>>(gray.ptr<unsigned char>(),gray.step,gx.ptr<float>(),gx.step,gy.ptr<float>(),gy.step,
        gray.cols,gray.rows,float(c.x),float(c.y),float(radius),float(band),buffers.device);
    else radial<<<1,128,0,s>>>(gray.ptr<unsigned char>(),gray.step,gx.ptr<float>(),gx.step,gy.ptr<float>(),gy.step,
        gray.cols,gray.rows,float(c.x),float(c.y),float(radius),float(band),polarity,adaptiveContrast,buffers.device);check(cudaGetLastError());
    check(cudaMemcpyAsync(buffers.host,buffers.device,128*sizeof(ArcEdge),cudaMemcpyDeviceToHost,s));check(cudaStreamSynchronize(s));
    std::vector<ArcEdge> result;for(int i=0;i<128;++i)if(buffers.host[i].valid)result.push_back(buffers.host[i]);return result;
}
