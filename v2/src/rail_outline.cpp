#include "rail_outline.hpp"
#include <opencv2/imgproc.hpp>

namespace outline {
namespace {
constexpr int Samples=48;
using Contour=std::array<cv::Point2d,Samples>;
struct Model {
    const glint::Rig& rig;
    cv::Vec2d origin,axis;
    std::optional<Contour> contour(double s) const {
        auto p=origin+s*axis;
        cv::Vec3d c(p[0],0,p[1]);
        double distance=cv::norm(c);
        if(c[2]<=rig.radius)return {};
        auto n=c/distance;
        cv::Vec3d v(0,1,0),u=v.cross(n);
        const double angle=std::asin(rig.radius/distance);
        static const auto unitCircle=[]{
            Contour table;
            for(int i=0;i<Samples;++i){double t=2*CV_PI*i/Samples;table[i]={std::cos(t),std::sin(t)};}
            return table;
        }();
        const double sa=std::sin(angle),ca=std::cos(angle);
        const auto& d=rig.distortion;
        auto k=[&](size_t i){return i<d.size()?d[i]:0.;};
        Contour result;
        for(int i=0;i<Samples;++i){
            auto ray=ca*n+sa*(unitCircle[i].x*u+unitCircle[i].y*v);
            if(ray[2]<=0)return {};
            double x=ray[0]/ray[2],y=ray[1]/ray[2];
            double r2=x*x+y*y,r4=r2*r2,r6=r4*r2;
            double gain=(1+k(0)*r2+k(1)*r4+k(4)*r6)/(1+k(5)*r2+k(6)*r4+k(7)*r6);
            double rawX=x*gain+2*k(2)*x*y+k(3)*(r2+2*x*x);
            double rawY=y*gain+k(2)*(r2+2*y*y)+2*k(3)*x*y;
            result[i]={rig.k(0,0)*rawX+rig.k(0,2),rig.k(1,1)*rawY+rig.k(1,2)};
        }
        for(auto q:result)if(!std::isfinite(q.x)||!std::isfinite(q.y))return {};
        return result;
    }
};
struct Hypothesis {double s;Contour points;int sequence;};
struct Match { double s=0,score=0,support=0;bool valid=false; };
double scaleAt(const Model& model,double s){
    auto a=model.contour(s-.0005),b=model.contour(s+.0005);
    if(!a||!b)return 0;
    double scale=0;
    for(int i=0;i<Samples;++i)scale+=cv::norm((*a)[i]-(*b)[i]);
    return scale/(Samples*.001);
}

// Split calibrated rail intervals until the whole projected outline moves
// at most 1.4 px. Keep the search budget explicit for a CPU-only platform.
bool sampleRail(const Model& model,double lo,double hi,std::vector<Hypothesis>& result){
    constexpr int InitialIntervals=32,MaxSteps=4096,MaxDepth=15;
    constexpr double MaxMove2=1.4*1.4;
    auto first=model.contour(lo);
    if(!first)return false;
    result.reserve(1024);
    result.push_back({lo,*first,0});
    auto split=[&](auto&& self,double a,const Contour& pa,double b,const Contour& pb,int depth)->bool{
        bool fits=true;
        for(int i=0;i<Samples;++i){
            auto d=pb[i]-pa[i];
            if(d.dot(d)>MaxMove2){fits=false;break;}
        }
        if(fits){
            if(result.size()>=MaxSteps)return false;
            result.push_back({b,pb,int(result.size())});
            return true;
        }
        if(depth==MaxDepth)return false;
        double mid=(a+b)/2;
        auto center=model.contour(mid);
        return center&&self(self,a,pa,mid,*center,depth+1)&&self(self,mid,*center,b,pb,depth+1);
    };
    double a=lo;
    for(int i=1;i<=InitialIntervals;++i){
        double b=lo+(hi-lo)*i/InitialIntervals;
        auto last=model.contour(b);
        if(!last||!split(split,a,*first,b,*last,0))return false;
        a=b;first=last;
    }
    return true;
}

std::optional<Observation> search(const cv::Mat& frame,const glint::Rig& rig,const rail::Config& track,
                                  double theta,std::optional<double> predictedS,Diagnostics* diagnostic){
    if(diagnostic){diagnostic->status="geometry";diagnostic->diameterPx=0;diagnostic->curve.clear();}
    cv::Vec2d axis(std::cos(theta),std::sin(theta));
    cv::Vec2d origin=track.pivot-track.camera+track.normalOffset*cv::Vec2d(-axis[1],axis[0]);
    Model model{rig,{origin[0],-origin[1]},{axis[0],-axis[1]}};
    double scale=0,lo=track.sMin,hi=track.sMax;
    if(frame.type()!=CV_8UC1&&frame.type()!=CV_8UC3)return {};
    int count=0;
    if(predictedS){
        if(!std::isfinite(*predictedS)||*predictedS<lo||*predictedS>hi)return {};
        if(diagnostic){
            if(auto center=model.contour(*predictedS)){
                auto extents=std::minmax_element(center->begin(),center->end(),[](auto a,auto b){return a.y<b.y;});
                diagnostic->diameterPx=extents.second->y-extents.first->y;
            }
        }
        scale=scaleAt(model,*predictedS);
        if(!std::isfinite(scale)||scale<500)return {};
        double half=std::min(.006,12/scale);
        lo=std::max(lo,*predictedS-half);hi=std::min(hi,*predictedS+half);
        count=std::max(2,int(std::ceil((hi-lo)*scale/.65)));
    }
    std::vector<Hypothesis> hypotheses;
    if(predictedS){
        for(int j=0;j<=count;++j){
            double s=lo+(hi-lo)*j/count;
            if(auto points=model.contour(s))hypotheses.push_back({s,*points,j});
        }
    }else{
        if(!sampleRail(model,lo,hi,hypotheses)){
            if(diagnostic)diagnostic->status="rail_budget_or_geometry";
            return {};
        }
        hypotheses.erase(std::remove_if(hypotheses.begin(),hypotheses.end(),[&](const Hypothesis& h){
            return std::any_of(h.points.begin(),h.points.end(),[&](cv::Point2d p){
                return p.x<4||p.x>frame.cols-5||p.y<4||p.y>frame.rows-5;
            });
        }),hypotheses.end());
    }
    double left=frame.cols,top=frame.rows,right=0,bottom=0;
    for(const auto& h:hypotheses)for(auto p:h.points){
        left=std::min(left,p.x);right=std::max(right,p.x);top=std::min(top,p.y);bottom=std::max(bottom,p.y);
    }
    const bool smallRoi=!hypotheses.empty()&&(right-left<10||bottom-top<10);
    if(smallRoi&&(!diagnostic||!diagnostic->captureCurve)){
        if(diagnostic)diagnostic->status="small_roi";
        return {};
    }
    if(hypotheses.empty()||(predictedS&&right-left>230)||bottom-top>230||
       left<4||top<4||right>frame.cols-5||bottom>frame.rows-5)return {};
    cv::Rect roi(cvFloor(left)-3,cvFloor(top)-3,cvCeil(right)-cvFloor(left)+7,cvCeil(bottom)-cvFloor(top)+7);
    cv::Mat gray,dx,dy;
    if(frame.type()==CV_8UC1)cv::GaussianBlur(frame(roi),gray,{3,3},.7,0,cv::BORDER_DEFAULT|cv::BORDER_ISOLATED);
    else{
        cv::cvtColor(frame(roi),gray,cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray,gray,{3,3},.7);
    }
    cv::Sobel(gray,dx,CV_16S,1,0,3);
    cv::Sobel(gray,dy,CV_16S,0,1,3);
    // Directional non-maximum suppression on the small ROI avoids a threaded
    // full edge detector on the rare, latency-sensitive fallback path.
    cv::Mat magnitude(gray.size(),CV_32S);
    for(int y=0;y<gray.rows;++y){
        const auto* gx=dx.ptr<short>(y);const auto* gy=dy.ptr<short>(y);
        auto* row=magnitude.ptr<int>(y);
        for(int x=0;x<gray.cols;++x)row[x]=gx[x]*gx[x]+gy[x]*gy[x];
    }
    cv::Mat edges=cv::Mat::zeros(gray.size(),CV_8U);
    cv::Mat offsets(gray.size(),CV_32FC2);
    for(int y=1;y<gray.rows-1;++y)for(int x=1;x<gray.cols-1;++x){
        int m=magnitude.at<int>(y,x);
        // Geometry now supplies a stronger gate; retain faint sections of the steel rim.
        if(m<28*28)continue;
        int gx=dx.at<short>(y,x),gy=dy.at<short>(y,x);
        int sx=std::abs(gy)*1000>std::abs(gx)*2414?0:1;
        int sy=std::abs(gx)*1000>std::abs(gy)*2414?0:((gx<0)==(gy<0)?1:-1);
        int before=magnitude.at<int>(y-sy,x-sx),after=magnitude.at<int>(y+sy,x+sx);
        if(m>=before&&m>after){
            // Interpolate the gradient ridge along the suppression direction.
            float offset=.5f*(before-after)/(before-2*m+after);
            offsets.at<cv::Vec2f>(y,x)={offset*sx,offset*sy};
            edges.at<unsigned char>(y,x)=255;
        }
    }
    std::vector<Match> scores;
    Match best;
    auto evaluate=[&](const Hypothesis& hypothesis,bool prune=false){
        int hits=0,sectors[8]{};
        std::array<double,Samples> weights{};
        double quality=0;
        for(int i=0;i<Samples;++i){
            auto p=hypothesis.points[i]-cv::Point2d(roi.x,roi.y);
            if(p.x<2||p.y<2||p.x>roi.width-3||p.y>roi.height-3)continue;
            auto tangent=hypothesis.points[(i+1)%Samples]-hypothesis.points[(i+Samples-1)%Samples];
            auto normal=cv::Point2d(-tangent.y,tangent.x)/std::max(1e-9,cv::norm(tangent));
            double nearest=2.25;
            for(int y=cvFloor(p.y)-1;y<=cvCeil(p.y)+1;++y)for(int x=cvFloor(p.x)-1;x<=cvCeil(p.x)+1;++x){
                if(!edges.at<unsigned char>(y,x))continue;
                auto offset=offsets.at<cv::Vec2f>(y,x);
                double ex=x+offset[0]-p.x,ey=y+offset[1]-p.y;
                double d=ex*ex+ey*ey;
                if(d>=nearest)continue;
                double gx=dx.at<short>(y,x),gy=dy.at<short>(y,x),dot=gx*normal.x+gy*normal.y;
                if(dot*dot>=.60*(gx*gx+gy*gy))nearest=d;
            }
            if(nearest<2.25){++hits;++sectors[i/6];weights[i]=1-nearest/2.25;quality+=weights[i];}
            // Exact early exits: an empty sector or an undersupported completed
            // quadrant cannot pass the final perimeter tests.
            if(prune&&((i%6==5&&sectors[i/6]==0)||
                       (i%12==11&&sectors[i/6]+sectors[i/6-1]<5)||
                       hits+Samples-1-i<30))return Match{hypothesis.s};
        }
        // A visible sphere must have support around the full perimeter.
        // Contrast sign may reverse on a steel ball, so match normals up to sign.
        int pairs=0;
        double bilateral=0;
        for(int i=0;i<Samples/2;++i){
            pairs+=(weights[i]>0&&weights[i+Samples/2]>0);
            bilateral+=std::min(weights[i],weights[i+Samples/2]);
        }
        bool allSectors=std::all_of(sectors,sectors+8,[](int n){return n>=1;});
        bool allQuadrants=true;
        for(int q=0;q<4;++q)allQuadrants&=sectors[2*q]+sectors[2*q+1]>=5;
        return Match{hypothesis.s,.75*quality/Samples+.25*bilateral/(Samples/2),
                     double(hits)/Samples,hits>=30&&pairs>=10&&allSectors&&allQuadrants};
    };
    size_t bestIndex=0;
    for(const auto& hypothesis:hypotheses){
        auto match=evaluate(hypothesis,!predictedS&&!(diagnostic&&diagnostic->captureCurve));
        if(match.valid&&(!best.valid||match.score>best.score)){best=match;bestIndex=scores.size();}
        scores.push_back(match);
        if(diagnostic&&diagnostic->captureCurve)
            diagnostic->curve.push_back({match.s,match.score,match.support,match.valid});
    }
    // The offline probe can inspect the objective below the size gate without
    // admitting a measurement that production would reject.
    if(smallRoi){diagnostic->status="small_roi";return {};}
    if(!best.valid||best.score<.43){
        if(diagnostic)diagnostic->status=best.valid?"below_score":"perimeter";
        return {};
    }
    const bool bracket=bestIndex>0&&bestIndex+1<scores.size()&&
        hypotheses[bestIndex+1].sequence-hypotheses[bestIndex-1].sequence==2;
    if(predictedS&&!bracket){if(diagnostic)diagnostic->status="boundary";return {};}
    if(!predictedS)scale=scaleAt(model,best.s);
    if(!std::isfinite(scale)||scale<500)return {};
    for(auto alternative:scores){
        double delta=std::abs(alternative.s-best.s)*scale;
        if(alternative.valid&&(predictedS?delta>=3&&alternative.score>=best.score-.08:
                                        delta>=6&&alternative.score>=.43)){
            if(diagnostic)diagnostic->status="ambiguous";
            return {};
        }
    }
    // Refine only inside the adjacent bracket and verify the actual outline.
    if(bracket){
        const auto prev=predictedS?scores[bestIndex-1]:evaluate(hypotheses[bestIndex-1]);
        const auto next=predictedS?scores[bestIndex+1]:evaluate(hypotheses[bestIndex+1]);
        const double l=best.s-prev.s,r=next.s-best.s;
        const double slopeL=(best.score-prev.score)/l,slopeR=(next.score-best.score)/r;
        const double curvature=(slopeR-slopeL)/(l+r),linear=slopeL+curvature*l;
        if(curvature<0&&prev.score<=best.score&&next.score<=best.score){
            double shift=-linear/(2*curvature);
            if(shift>=-l&&shift<=r){
                double s=best.s+shift;
                if(auto projected=model.contour(s)){
                    auto refined=evaluate({s,*projected,0});
                    if(refined.valid&&refined.score>=best.score)best=refined;
                }
            }
        }
    }
    // Conservative provisional uncertainty; roughly 2 pixels with an absolute floor.
    double sigma=std::max(.0005,2/scale);
    if(diagnostic)diagnostic->status="accepted";
    return Observation{best.s,sigma*sigma,best.support,scale};
}
}
std::optional<Observation> observe(const cv::Mat& frame,const glint::Rig& rig,const rail::Config& track,
                                   double theta,double predictedS,Diagnostics* diagnostic){
    return search(frame,rig,track,theta,predictedS,diagnostic);
}
std::optional<Observation> acquire(const cv::Mat& frame,const glint::Rig& rig,const rail::Config& track,double theta,Diagnostics* diagnostic){
    return search(frame,rig,track,theta,std::nullopt,diagnostic);
}
}
