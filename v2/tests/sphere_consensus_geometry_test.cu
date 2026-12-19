#include "sphere_consensus_math.cuh"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

struct Test {float3 rays[3],center;int accepted;};
__global__ void testKernel(Test* data){int i=threadIdx.x;if(i<4)data[i].accepted=aim_sphere::centreFromUnitTangents(data[i].rays[0],data[i].rays[1],data[i].rays[2],.02f,data[i].center);}
static void check(cudaError_t code){if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));}
int main()try{
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    using Vec=std::array<double,3>;Vec centers[3]={{0,0,.3},{.1,.02,.4},{-.07,-.02,.55}};Test data[4]{};
    for(int i=0;i<3;++i){auto c=centers[i];double length=std::sqrt(c[0]*c[0]+c[1]*c[1]+c[2]*c[2]);
        Vec n={c[0]/length,c[1]/length,c[2]/length};Vec u={-n[2],0,n[0]};double un=std::hypot(u[0],u[2]);for(auto& x:u)x/=un;
        Vec v={n[1]*u[2]-n[2]*u[1],n[2]*u[0]-n[0]*u[2],n[0]*u[1]-n[1]*u[0]};double alpha=std::asin(.02/length);
        for(int j=0;j<3;++j){double angle=j*2.09439510239319549;Vec q;
            for(int k=0;k<3;++k)q[k]=n[k]*std::cos(alpha)+(u[k]*std::cos(angle)+v[k]*std::sin(angle))*std::sin(alpha);
            data[i].rays[j]=make_float3(float(q[0]),float(q[1]),float(q[2]));}}
    for(auto& ray:data[3].rays)ray=make_float3(0,0,1);
    Test* device=nullptr;check(cudaMalloc(&device,sizeof(data)));check(cudaMemcpy(device,data,sizeof(data),cudaMemcpyHostToDevice));
    testKernel<<<1,32>>>(device);check(cudaGetLastError());check(cudaMemcpy(data,device,sizeof(data),cudaMemcpyDeviceToHost));check(cudaFree(device));
    for(int i=0;i<3;++i){auto p=data[i].center;auto c=centers[i];double e=std::sqrt(std::pow(p.x-c[0],2)+std::pow(p.y-c[1],2)+std::pow(p.z-c[2],2));
        if(!data[i].accepted||e>.0001)throw std::runtime_error("CUDA tangent-ray sphere reconstruction error");}
    if(data[3].accepted)throw std::runtime_error("Degenerate ray triple accepted");
    std::cout<<"PASS: CUDA three-tangent sphere geometry, independent rays and degenerate rejection\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
