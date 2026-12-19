// Explicit single-owner AX IVPS bridge. Camera/SDK owns group initialization.
// Build with the matching AX620E MSP headers and libax_ivps/libax_sys.
#include "ax_ivps_api.h"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>

namespace {
uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Buffer {
    AX_VIDEO_FRAME_T frame{};
    void *ptr=nullptr;
    Buffer(AX_IMG_FORMAT_E format, int bytes, int width=320, int height=64) {
        frame.u32Width=width; frame.u32Height=height;
        frame.enImgFormat=format;
        frame.u32PicStride[0]=width; frame.u32PicStride[1]=width;
        frame.u32FrameSize=bytes;
        if (AX_SYS_MemAllocCached(&frame.u64PhyAddr[0], &ptr, bytes, 256,
                                 reinterpret_cast<const AX_S8*>("aim_ivps")))
            throw std::runtime_error("AX memory allocation failed");
        frame.u64VirAddr[0]=reinterpret_cast<AX_U64>(ptr);
        if (format==AX_FORMAT_YUV420_SEMIPLANAR_VU || format==AX_FORMAT_YUV420_SEMIPLANAR) {
            frame.u64PhyAddr[1]=frame.u64PhyAddr[0]+width*height;
            frame.u64VirAddr[1]=frame.u64VirAddr[0]+width*height;
        }
    }
    ~Buffer() { if(ptr) AX_SYS_MemFree(frame.u64PhyAddr[0],ptr); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
};
struct Lease {
    int group, channel;
    AX_VIDEO_FRAME_T frame{};
    bool acquired=false;
    ~Lease() { if(acquired) AX_IVPS_ReleaseChnFrame(group,channel,&frame); }
    int release() {
        if(!acquired) return 0;
        const int result=AX_IVPS_ReleaseChnFrame(group,channel,&frame);
        acquired=false;
        return result;
    }
};
struct Context {
    int group, channel;
    Buffer small{AX_FORMAT_YUV420_SEMIPLANAR_VU,320*64*3/2};
    // CPU-written RGB scratch. Physical allocation is retained for ABI/resource
    // parity with the audited bridge; it is not passed to a TDP conversion.
    Buffer rgb{AX_FORMAT_BGR888,320*64*3};
    std::unique_ptr<Buffer> replay;
    std::map<std::pair<AX_U64,AX_U32>,void*> mappings;
    Context(int g,int c):group(g),channel(c) {}
    ~Context() {
        for(auto &item:mappings) AX_SYS_Munmap(item.second,item.first.second);
    }
    void* mapped(AX_U64 physical,AX_U32 bytes) {
        const auto key=std::make_pair(physical,bytes);
        auto found=mappings.find(key);
        if(found!=mappings.end()) return found->second;
        auto ptr=AX_SYS_MmapCache(physical,bytes);
        if(!ptr) throw std::runtime_error("source mapping failed");
        mappings.emplace(key,ptr);
        return ptr;
    }
    int prepare(const uint8_t *roi,uint8_t *tile) {
        // Offline audit: same hardware kernel, with an owned physical source.
        // Width is padded to 16 pixels; crop remains exactly 1300x260.
        if(!replay) replay=std::make_unique<Buffer>(AX_FORMAT_YUV420_SEMIPLANAR_VU,1312*390,1312,260);
        auto ptr=static_cast<uint8_t*>(replay->ptr);
        for(int row=0;row<390;row++) std::memcpy(ptr+row*1312,roi+row*1300,1300);
        int error=AX_SYS_MflushCache(replay->frame.u64PhyAddr[0],ptr,replay->frame.u32FrameSize);
        if(error) return error;
        auto cropped=replay->frame;
        cropped.s16CropWidth=1300;cropped.s16CropHeight=260;
        error=hardware_tile(cropped);
        if(error) return error;
        std::memcpy(tile+128*320*3,rgb.ptr,320*64*3);
        return 0;
    }
    int hardware_tile(const AX_VIDEO_FRAME_T &cropped) {
        AX_IVPS_CROP_RESIZE_ATTR_T attr{};
        attr.tAspectRatio.eMode=AX_IVPS_ASPECT_RATIO_STRETCH;
        attr.eSclType=AX_IVPS_SCL_TYPE_BILINEAR;
        attr.eSclInput=AX_IVPS_SCL_INPUT_MONOPOLY;
        attr.nAlpha=255;
        int error=AX_IVPS_CropResizeVpp(&cropped,&small.frame,&attr);
        if(error) return error;
        // On this firmware the synchronous TDP RGB call returned success while
        // leaving its destination unchanged. Only VPP is used here. Convert the
        // 20k-pixel NV21 tile with the already-verified BT.601 integer equations.
        error=AX_SYS_MinvalidateCache(small.frame.u64PhyAddr[0],small.ptr,small.frame.u32FrameSize);
        if(error) return error;
        const auto input=static_cast<const uint8_t*>(small.ptr);
        auto output=static_cast<uint8_t*>(rgb.ptr);
        auto clamp=[](int v) -> uint8_t {return v<0 ? 0 : (v>255 ? 255 : v);};
        for(int y=0;y<64;y++) for(int x=0;x<320;x++) {
            const int yy=input[y*320+x];
            const int uv=320*64+(y/2)*320+(x&~1);
            const int v=int(input[uv])-128,u=int(input[uv+1])-128;
            const int lum=(yy>16 ? yy-16 : 0)*1220542;
            const int offset=(y*320+x)*3;
            output[offset]=clamp((lum+1673527*v+(1<<19))>>20);
            output[offset+1]=clamp((lum-409993*u-852492*v+(1<<19))>>20);
            output[offset+2]=clamp((lum+2116026*u+(1<<19))>>20);
        }
        return 0;
    }
    int read(uint8_t *roi,uint8_t *tile,uint64_t *meta,int timeout,int hardware) {
        Lease lease{group,channel};
        const auto begin=now_ns();
        int error=AX_IVPS_GetChnFrame(group,channel,&lease.frame,timeout);
        if(error) return error;
        lease.acquired=true;
        const auto got=now_ns();
        auto &source=lease.frame;
        meta[0]=source.u64SeqNum; meta[1]=source.u64PTS;
        meta[2]=got-begin; meta[7]=got;
        // Reject unexpected compression/geometry before touching pixel storage.
        if(source.u32Width!=1920 || source.u32Height!=1080 ||
           source.enImgFormat!=AX_FORMAT_YUV420_SEMIPLANAR_VU ||
           source.stCompressInfo.enCompressMode!=AX_COMPRESS_MODE_NONE ||
           source.u32PicStride[0]<1920 || source.u32PicStride[1]<1920 ||
           !source.u64PhyAddr[0] || !source.u64PhyAddr[1]) return -101;
        const auto stride_y=source.u32PicStride[0];
        const auto stride_uv=source.u32PicStride[1];
        const AX_U32 ybytes=stride_y*1080, uvbytes=stride_uv*540;
        auto y=static_cast<uint8_t*>(mapped(source.u64PhyAddr[0],ybytes));
        auto uv=static_cast<uint8_t*>(mapped(source.u64PhyAddr[1],uvbytes));
        if((error=AX_SYS_MinvalidateCache(source.u64PhyAddr[0],y,ybytes))) return error;
        if((error=AX_SYS_MinvalidateCache(source.u64PhyAddr[1],uv,uvbytes))) return error;
        const auto mapped_at=now_ns();
        for(int row=0;row<260;row++)
            std::memcpy(roi+row*1300,y+(460+row)*stride_y+400,1300);
        for(int row=0;row<130;row++)
            std::memcpy(roi+(260+row)*1300,uv+(230+row)*stride_uv+400,1300);
        const auto copied=now_ns();
        if(hardware) {
            auto cropped=source;
            cropped.s16CropX=400; cropped.s16CropY=460;
            cropped.s16CropWidth=1300; cropped.s16CropHeight=260;
            if((error=hardware_tile(cropped))) return error;
        }
        const auto processed=now_ns();
        if(hardware) std::memcpy(tile+128*320*3,rgb.ptr,320*64*3);
        const auto delivered=now_ns();
        error=lease.release();
        meta[3]=copied-mapped_at; meta[4]=processed-copied;
        meta[5]=delivered-processed; meta[6]=now_ns()-delivered;
        meta[8]=mapped_at-got; meta[9]=mappings.size();
        return error;
    }
};
}
extern "C" {
int aim_ivps_front_abi() {return 1;}
void* aim_ivps_open(int group,int channel) {
    if(group<0 || group>15 || channel<0 || channel>4) return nullptr;
    try {return new Context(group,channel);} catch(...) {return nullptr;}
}
void aim_ivps_close(void *context) {delete static_cast<Context*>(context);}
int aim_ivps_read(void *context,uint8_t *roi,uint64_t roi_bytes,
                  uint8_t *tile,uint64_t tile_bytes,uint64_t *meta,
                  uint64_t meta_count,int timeout,int hardware) {
    if(!context || !roi || roi_bytes!=1300*390 || !tile || tile_bytes!=320*320*3 ||
       !meta || meta_count!=10 || timeout<0 || timeout>5000 || (hardware!=0 && hardware!=1)) return -100;
    std::memset(meta,0,10*sizeof(uint64_t));
    try {return static_cast<Context*>(context)->read(roi,tile,meta,timeout,hardware);}
    catch(...) {return -102;}
}
int aim_ivps_prepare(void *context,const uint8_t *roi,uint64_t roi_bytes,uint8_t *tile,uint64_t tile_bytes) {
    if(!context || !roi || roi_bytes!=1300*390 || !tile || tile_bytes!=320*320*3) return -100;
    try {return static_cast<Context*>(context)->prepare(roi,tile);} catch(...) {return -102;}
}
}
