// No camera required: fake AX backend exercises ownership and padded planes.
#include "ivps_front.cpp"
#include <cassert>
#include <cstdlib>
#include <vector>
#include <iostream>
namespace {
int failure=0,allocs=0,alloc_calls=0,gets=0,releases=0,maps=0,unmaps=0;
std::vector<uint8_t> yplane(1984*1080),uvplane(1968*540);
}
extern "C" {
AX_S32 AX_SYS_MemAllocCached(AX_U64 *physical,AX_VOID **ptr,AX_U32 size,AX_U32,const AX_S8*) {
    ++alloc_calls;
    if((failure==8 && alloc_calls==1) || (failure==9 && alloc_calls==2)) return -8;
    *ptr=std::malloc(size);*physical=reinterpret_cast<AX_U64>(*ptr);++allocs;return 0;
}
AX_S32 AX_SYS_MemAlloc(AX_U64 *physical,AX_VOID **ptr,AX_U32 size,AX_U32 align,const AX_S8 *token) {
    return AX_SYS_MemAllocCached(physical,ptr,size,align,token);
}
AX_S32 AX_SYS_MemFree(AX_U64,AX_VOID *ptr) {std::free(ptr);--allocs;return 0;}
AX_VOID *AX_SYS_MmapCache(AX_U64 physical,AX_U32) {
    if(failure==3 && maps==1) return nullptr;
    ++maps;return reinterpret_cast<void*>(physical);
}
AX_S32 AX_SYS_Munmap(AX_VOID*,AX_U32) {++unmaps;return 0;}
AX_S32 AX_SYS_MinvalidateCache(AX_U64,AX_VOID*,AX_U32 bytes) {return failure==4 ? -4 : (failure==6 && bytes==320*64*3/2 ? -6 : 0);}
AX_S32 AX_SYS_MflushCache(AX_U64,AX_VOID*,AX_U32) {return 0;}
AX_S32 AX_IVPS_GetChnFrame(IVPS_GRP,IVPS_CHN,AX_VIDEO_FRAME_T *f,AX_S32) {
    ++gets;if(failure==1) return -1;
    *f={};f->u32Width=failure==2 ? 1280 : 1920;f->u32Height=1080;
    f->enImgFormat=AX_FORMAT_YUV420_SEMIPLANAR_VU;
    f->u32PicStride[0]=1984;f->u32PicStride[1]=1968;
    f->u64PhyAddr[0]=reinterpret_cast<AX_U64>(yplane.data());
    f->u64PhyAddr[1]=reinterpret_cast<AX_U64>(uvplane.data());
    f->u64SeqNum=123;f->u64PTS=456;
    return 0;
}
AX_S32 AX_IVPS_ReleaseChnFrame(IVPS_GRP,IVPS_CHN,AX_VIDEO_FRAME_T*) {++releases;return failure==7 ? -7 : 0;}
AX_S32 AX_IVPS_CropResizeVpp(const AX_VIDEO_FRAME_T *source,AX_VIDEO_FRAME_T *target,const AX_IVPS_CROP_RESIZE_ATTR_T*) {
    assert((source->s16CropX==400 && source->s16CropY==460) || (source->s16CropX==0 && source->s16CropY==0));
    assert(source->s16CropWidth==1300 && source->s16CropHeight==260);
    std::memset(reinterpret_cast<void*>(target->u64VirAddr[0]),73,320*64);
    std::memset(reinterpret_cast<void*>(target->u64VirAddr[1]),128,320*32);
    return failure==5 ? -5 : 0;
}
AX_S32 AX_IVPS_CscTdp(const AX_VIDEO_FRAME_T *source,AX_VIDEO_FRAME_T *target) {
    assert(source->enImgFormat==AX_FORMAT_YUV420_SEMIPLANAR);
    std::memset(reinterpret_cast<void*>(target->u64VirAddr[0]),73,target->u32FrameSize);
    return failure==6 ? -6 : 0;
}
}
int main() {
    for(size_t i=0;i<yplane.size();i++) yplane[i]=(i*7+i/1984)%251;
    for(size_t i=0;i<uvplane.size();i++) uvplane[i]=(i*3+i/1968)%253;
    std::vector<uint8_t> roi(1300*390),tile(320*320*3,114);
    uint64_t meta[10];
    for(int scenario=0;scenario<=9;scenario++) {
        failure=scenario;alloc_calls=gets=releases=maps=unmaps=0;
        auto ctx=aim_ivps_open(0,0);
        if(scenario>=8) {assert(!ctx);assert(allocs==0);continue;}
        assert(ctx && allocs==2);
        assert(aim_ivps_read(ctx,roi.data(),0,tile.data(),tile.size(),meta,10,500,1)==-100);
        assert(gets==0);
        const auto result=aim_ivps_read(ctx,roi.data(),roi.size(),tile.data(),tile.size(),meta,10,500,1);
        assert(gets==1);assert(releases==(scenario==1 ? 0 : 1));
        if(!scenario) {
            assert(result==0 && meta[0]==123 && meta[1]==456);
            for(int r=0;r<260;r++) for(int c=0;c<1300;c++)
                assert(roi[r*1300+c]==yplane[(460+r)*1984+400+c]);
            for(int r=0;r<130;r++) for(int c=0;c<1300;c++)
                assert(roi[(260+r)*1300+c]==uvplane[(230+r)*1968+400+c]);
            assert(tile[0]==114 && tile[128*320*3]==66 && tile[192*320*3]==114);
            // A second read reuses mappings and still returns each lease once.
            assert(aim_ivps_read(ctx,roi.data(),roi.size(),tile.data(),tile.size(),meta,10,500,0)==0);
            assert(gets==2 && releases==2 && maps==2);
            assert(aim_ivps_prepare(ctx,roi.data(),roi.size(),tile.data(),tile.size())==0);
            assert(allocs==3 && gets==2 && releases==2);
        } else assert(result!=0);
        aim_ivps_close(ctx);
        assert(allocs==0 && maps==unmaps);
    }
    std::cout << "IVPS lifecycle: 10 scenarios passed; padded/disjoint planes exact; all mappings/buffers released\n";
}
