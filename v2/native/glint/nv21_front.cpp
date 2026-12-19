// Fixed 1300x260 / 1920x260 NV21 RGB letterboxes, preserving OpenCV integer order.
// Reference: OpenCV color_yuv.simd.hpp BT.601 and resize.cpp 8-bit linear path.
// No source image/tensor address is retained. RGB padding is caller-owned/static.
#include <algorithm>
#include <cstdint>
#include <cmath>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

struct Pixel { int r,g,b; };
static inline int byte(int v){return std::max(0,std::min(255,v));}
static inline Pixel pixel(const uint8_t* data,int height,int64_t stride,int x,int y){
    int yy=std::max(int(data[int64_t(y)*stride+x])-16,0)*1220542;
    const auto* uv=data+int64_t(height+y/2)*stride+(x&~1);
    int v=int(uv[0])-128,u=int(uv[1])-128;
    return {byte((yy+1673527*v+(1<<19))>>20),
            byte((yy-852492*v-409993*u+(1<<19))>>20),
            byte((yy+2116026*u+(1<<19))>>20)};
}
API int aim_nv21_front_abi(){return 1;}
API int aim_nv21_tile(const uint8_t* data,int width,int height,int64_t stride,uint8_t* rgb,int64_t output_stride){
    if(!data||!rgb||width!=1300||height!=260||stride<width||output_stride<960)return -1;
    for(int dy=0;dy<64;dy++){
        int ny=130*dy+49,sy=ny/32,ay=ny%32;
        auto* out=rgb+int64_t(128+dy)*output_stride;
        for(int dx=0;dx<320;dx++){
            int nx=130*dx+49,sx=nx/32,ax=nx%32;
            auto a=pixel(data,height,stride,sx,sy),b=pixel(data,height,stride,sx+1,sy);
            auto c=pixel(data,height,stride,sx,sy+1),d=pixel(data,height,stride,sx+1,sy+1);
            auto blend=[&](int p,int q,int r,int s){
                int h0=p*(32-ax)+q*ax,h1=r*(32-ax)+s*ax;
                return uint8_t((((h0*(32-ay))>>8)+((h1*ay)>>8)+2)>>2);
            };
            out[3*dx]=blend(a.r,b.r,c.r,d.r);
            out[3*dx+1]=blend(a.g,b.g,c.g,d.g);
            out[3*dx+2]=blend(a.b,b.b,c.b,d.b);
        }
    }
    return 0;
}
// Additive entry point: old ABI-1 libraries keep their generic wide-ROI fallback.
// 1920x260 -> 320x43 has horizontal half-pixel weights exactly 1/2.
// Match OpenCV's float32 coordinate, 11-bit coefficients and uchar vertical
// rounding; convert only the four source taps, with byte clipping BEFORE resize.
API int aim_nv21_tile_wide(const uint8_t* data,int width,int height,int64_t stride,uint8_t* rgb,int64_t output_stride){
    if(!data||!rgb||width!=1920||height!=260||stride<width||output_stride<960)return -1;
    for(int dy=0;dy<43;dy++){
        float fy=float((dy+0.5)*(260.0/43.0)-0.5);
        int sy=int(fy);fy-=sy;
        int b0=int(std::lrintf((1.f-fy)*2048.f)),b1=int(std::lrintf(fy*2048.f));
        auto* out=rgb+int64_t(138+dy)*output_stride;
        for(int dx=0;dx<320;dx++){
            int sx=6*dx+2;
            auto a=pixel(data,height,stride,sx,sy),b=pixel(data,height,stride,sx+1,sy);
            auto c=pixel(data,height,stride,sx,sy+1),d=pixel(data,height,stride,sx+1,sy+1);
            auto blend=[&](int p,int q,int r,int s){
                return uint8_t((((b0*(p+q))>>10)+((b1*(r+s))>>10)+2)>>2);
            };
            out[3*dx]=blend(a.r,b.r,c.r,d.r);
            out[3*dx+1]=blend(a.g,b.g,c.g,d.g);
            out[3*dx+2]=blend(a.b,b.b,c.b,d.b);
        }
    }
    return 0;
}
API int aim_nv21_bgr_crop(const uint8_t* data,int width,int height,int64_t stride,int x0,int y0,int w,int h,uint8_t* bgr,int64_t output_stride){
    if(!data||!bgr||width<2||height<2||(width&1)||(height&1)||stride<width||w<1||h<1||x0<0||y0<0||x0>width-w||y0>height-h||output_stride<int64_t(w)*3)return -1;
    for(int y=0;y<h;y++){
        auto* out=bgr+int64_t(y)*output_stride;
        for(int x=0;x<w;x++){
            auto p=pixel(data,height,stride,x0+x,y0+y);
            out[3*x]=uint8_t(p.b);out[3*x+1]=uint8_t(p.g);out[3*x+2]=uint8_t(p.r);
        }
    }
    return 0;
}
// Additive ABI-1 operation. Monotonic clipping/rounding commutes with min:
// this is exactly min(B,G,R), including limited-range Y and saturated colors.
API int aim_nv21_white_crop(const uint8_t* data,int width,int height,int64_t stride,int x0,int y0,int w,int h,uint8_t* white,int64_t output_stride){
    if(!data||!white||width<2||height<2||(width&1)||(height&1)||stride<width||w<1||h<1||x0<0||y0<0||x0>width-w||y0>height-h||output_stride<w)return -1;
    for(int y=0;y<h;y++){
        auto* out=white+int64_t(y)*output_stride;
        const int sy=y0+y;
        for(int x=0;x<w;x++){
            const int sx=x0+x;
            int yy=std::max(int(data[int64_t(sy)*stride+sx])-16,0)*1220542;
            const auto* uv=data+int64_t(height+sy/2)*stride+(sx&~1);
            int v=int(uv[0])-128,u=int(uv[1])-128;
            int chroma=std::min(1673527*v,std::min(-852492*v-409993*u,2116026*u));
            out[x]=uint8_t(byte((yy+chroma+(1<<19))>>20));
        }
    }
    return 0;
}
