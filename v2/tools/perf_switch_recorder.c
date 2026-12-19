#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

/* Informational context-switch records, without tracepoint support or timer
 * sampling. Buffer in bounded RAM; write only after monitoring stops. */
static volatile sig_atomic_t stopping;
static void stop_handler(int sig) { (void)sig; stopping=1; }
static uint64_t now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return (uint64_t)t.tv_sec*1000000000ULL+t.tv_nsec; }
struct ring { int fd; void *map; size_t map_bytes; unsigned char *saved; size_t used, cap; uint64_t records, overflow; };
static void ring_copy(struct ring *r,uint64_t off,void *dst,size_t len) {
    struct perf_event_mmap_page *p=r->map;
    size_t pos=off%p->data_size,first=p->data_size-pos;
    if(first>len)first=len;
    memcpy(dst,(char*)r->map+p->data_offset+pos,first);
    if(first<len)memcpy((char*)dst+first,(char*)r->map+p->data_offset,len-first);
}
static int drain(struct ring *r) {
    struct perf_event_mmap_page *p=r->map;
    uint64_t head=__atomic_load_n(&p->data_head,__ATOMIC_ACQUIRE),tail=p->data_tail;
    if(head-tail>p->data_size) {r->overflow++;return -1;}
    while(tail<head) {
        struct perf_event_header h;ring_copy(r,tail,&h,sizeof(h));
        if(h.size<sizeof(h) || tail+h.size>head || r->used+h.size>r->cap) {r->overflow++;return -1;}
        ring_copy(r,tail,r->saved+r->used,h.size);r->used+=h.size;tail+=h.size;r->records++;
    }
    __atomic_store_n(&p->data_tail,tail,__ATOMIC_RELEASE);return 0;
}
static int open_ring(struct ring *r,int cpu) {
    struct perf_event_attr a;memset(&a,0,sizeof(a));
    a.type=PERF_TYPE_SOFTWARE;a.size=PERF_ATTR_SIZE_VER5;a.config=PERF_COUNT_SW_DUMMY;
    a.disabled=1;a.context_switch=1;a.comm=1;a.comm_exec=1;a.task=1;
    a.sample_id_all=1;a.sample_type=PERF_SAMPLE_TID|PERF_SAMPLE_TIME|PERF_SAMPLE_CPU;
    a.use_clockid=1;a.clockid=CLOCK_MONOTONIC;
    r->fd=syscall(__NR_perf_event_open,&a,-1,cpu,-1,PERF_FLAG_FD_CLOEXEC);
    if(r->fd<0) {fprintf(stderr,"perf_event_open CPU%d: %s\n",cpu,strerror(errno));return -1;}
    r->map_bytes=(512+1)*(size_t)sysconf(_SC_PAGESIZE);
    r->map=mmap(NULL,r->map_bytes,PROT_READ|PROT_WRITE,MAP_SHARED,r->fd,0);
    if(r->map==MAP_FAILED){perror("mmap");return -1;}
    r->cap=32U*1024U*1024U;r->saved=malloc(r->cap);
    if(!r->saved){perror("malloc");return -1;}
    return 0;
}
static int dump(const char *path,const void *data,size_t len) {
    FILE *f=fopen(path,"wb");if(!f){perror(path);return -1;}
    int failed=fwrite(data,1,len,f)!=len;if(fclose(f))failed=1;return failed?-1:0;
}
int main(int argc,char **argv) {
    if(argc!=3){fprintf(stderr,"usage: recorder NEW_OUTPUT_DIRECTORY MAX_SECONDS\n");return 2;}
    double seconds=atof(argv[2]);if(seconds<=0 || seconds>300)return 2;
    if(mkdir(argv[1],0700)) {perror("mkdir");return 2;}
    struct ring rings[2];memset(rings,0,sizeof(rings));
    for(int c=0;c<2;c++)if(open_ring(&rings[c],c))return 3;
    cpu_set_t cpus;CPU_ZERO(&cpus);CPU_SET(0,&cpus);
    if(sched_setaffinity(0,sizeof(cpus),&cpus) || setpriority(PRIO_PROCESS,0,19)){perror("recorder scheduling");return 3;}
    signal(SIGUSR1,stop_handler);signal(SIGTERM,stop_handler);signal(SIGINT,stop_handler);
    size_t irq_cap=16U*1024U*1024U,irq_used=0;char *irq=malloc(irq_cap);
    if(!irq)return 3;
    uint64_t start=now_ns(),next_irq=start;char path[1024];int failed=0;
    for(int c=0;c<2;c++)if(ioctl(rings[c].fd,PERF_EVENT_IOC_ENABLE,0)){perror("enable");return 3;}
    snprintf(path,sizeof(path),"%s/ready.json",argv[1]);
    FILE *ready=fopen(path,"wx");if(!ready)return 3;
    fprintf(ready,"{\"pid\":%d,\"begin_ns\":%llu,\"clock\":\"CLOCK_MONOTONIC\",\"record_type\":\"PERF_RECORD_SWITCH_CPU_WIDE\",\"recorder_cpu\":0,\"nice\":19}\n",getpid(),(unsigned long long)start);fclose(ready);
    printf("READY %d\n",getpid());fflush(stdout);
    while(!stopping && now_ns()-start<(uint64_t)(seconds*1e9)) {
        for(int c=0;c<2;c++)if(drain(&rings[c])){failed=1;stopping=1;}
        uint64_t t=now_ns();
        if(t>=next_irq) {
            char temp[32768];int n=snprintf(temp,sizeof(temp),"\nTIME %llu\n",(unsigned long long)t);
            const char *names[]={"/proc/interrupts","/proc/softirqs","/proc/stat"};
            for(int i=0;i<3;i++) {
                n+=snprintf(temp+n,sizeof(temp)-(size_t)n,"FILE %s\n",names[i]);
                int fd=open(names[i],O_RDONLY|O_CLOEXEC);
                if(fd<0){failed=1;stopping=1;break;}
                ssize_t count=read(fd,temp+n,sizeof(temp)-(size_t)n-1);close(fd);
                if(count<0){failed=1;stopping=1;break;}n+=(int)count;
            }
            if(irq_used+(size_t)n>irq_cap){failed=1;stopping=1;}
            else{memcpy(irq+irq_used,temp,(size_t)n);irq_used+=(size_t)n;}
            next_irq=t+100000000ULL;
        }
        struct timespec pause={0,10000000};nanosleep(&pause,NULL);
    }
    uint64_t end=now_ns();
    for(int c=0;c<2;c++){ioctl(rings[c].fd,PERF_EVENT_IOC_DISABLE,0);if(drain(&rings[c]))failed=1;}
    for(int c=0;c<2;c++){snprintf(path,sizeof(path),"%s/cpu%d.perf",argv[1],c);if(dump(path,rings[c].saved,rings[c].used))failed=1;}
    snprintf(path,sizeof(path),"%s/irq-samples.txt",argv[1]);if(dump(path,irq,irq_used))failed=1;
    snprintf(path,sizeof(path),"%s/summary.json",argv[1]);FILE *summary=fopen(path,"wx");
    if(!summary)return 4;
    fprintf(summary,"{\"begin_ns\":%llu,\"end_ns\":%llu,\"failed\":%s,\"irq_bytes\":%zu,\"cpu\":[",(unsigned long long)start,(unsigned long long)end,failed?"true":"false",irq_used);
    for(int c=0;c<2;c++)fprintf(summary,"%s{\"cpu\":%d,\"bytes\":%zu,\"records\":%llu,\"overflow\":%llu}",c?",":"",c,rings[c].used,(unsigned long long)rings[c].records,(unsigned long long)rings[c].overflow);
    fprintf(summary,"]}\n");fclose(summary);
    for(int c=0;c<2;c++){munmap(rings[c].map,rings[c].map_bytes);close(rings[c].fd);free(rings[c].saved);}free(irq);
    return failed?4:0;
}
