// Measurement-only replay of the production rail::Filter. This is deliberately
// separate from image detection, so response/noise experiments use one estimator.
#include "bearing_track.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

int main(int argc,char** argv)try{
    if(argc!=4)throw std::runtime_error("rail_filter_replay CONFIG MEASUREMENTS_CSV OUTPUT_CSV");
    auto config=rail::Config::read(argv[1]);rail::Filter filter(config);
    std::ifstream input(argv[2]);std::ofstream output(argv[3]);if(!input||!output)throw std::runtime_error("Cannot open replay input/output");
    std::string line;if(!std::getline(input,line))throw std::runtime_error("Empty measurements");if(!line.empty()&&line.back()=='\r')line.pop_back();
    const std::string basic="time_s,s_m,variance_m2,valid,horizon_s";
    const bool extended=line==basic+",source,trusted";
    if(line!=basic&&!extended)throw std::runtime_error("Unexpected measurements header");
    output<<std::setprecision(17)<<"time_s,observed,status,derivatives_valid,prediction_valid,s_m,velocity_m_s,acceleration_m_s2,next_s_m,sigma_m,velocity_valid,velocity_quality,feedback_velocity_m_s,observation_rejected,consecutive_rejections\n";
    while(std::getline(input,line)){
        if(!line.empty()&&line.back()=='\r')line.pop_back();std::stringstream stream(line);std::string field;std::vector<std::string> fields;
        while(std::getline(stream,field,','))fields.push_back(field);if(fields.size()!=(extended?7u:5u))throw std::runtime_error("Bad measurement row");
        auto number=[&](int i){size_t end=0;double v=std::stod(fields[i],&end);if(end!=fields[i].size()||!std::isfinite(v))throw std::runtime_error("Invalid measurement number");return v;};
        double t=number(0),s=number(1),variance=number(2),valid=number(3),horizon=number(4);if(valid!=0&&valid!=1)throw std::runtime_error("Invalid validity flag");
        auto source=rail::ObservationSource::Unknown;bool trusted=true;
        if(extended){
            if(fields[5]=="glint")source=rail::ObservationSource::Glint;
            else if(fields[5]=="outline")source=rail::ObservationSource::Outline;
            else if(fields[5]!="unknown")throw std::runtime_error("Invalid observation source");
            double value=number(6);
            if(value!=0&&value!=1)throw std::runtime_error("Invalid trusted flag");
            trusted=value==1;
        }
        auto state=filter.step(t,horizon,valid?std::optional<double>(s):std::nullopt,variance,trusted,source);
        output<<t<<','<<state.observed<<','<<state.status<<','<<state.derivativesValid<<','<<state.predictionValid<<',';
        if(state.valid)output<<state.s;output<<',';if(state.derivativesValid)output<<state.velocity;output<<',';
        if(state.derivativesValid)output<<state.acceleration;output<<',';if(state.predictionValid)output<<state.nextS;output<<',';
        if(state.valid)output<<state.sigma;
        output<<','<<state.velocityValid<<','<<state.velocityQuality<<',';
        if(state.velocityValid)output<<state.velocity;
        output<<','<<state.observationRejected<<','<<state.consecutiveRejections<<'\n';
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
