#include "Predictor.h"
#include"BuildingAnalyzer.h"
#include "BuildingExporter.h"
#include<opencv2/imgcodecs.hpp>
#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <string>

int main (int argc, char * arg[]){
    if(argc!=4 && argc!=3&&argc!=5&&argc!=6&&argc!=7){
        std::cerr<<"Usage: bds_predict weights image [cpu|cuda] [bn|no-bn] [stride] [weighted|uniform]"<<std::endl;
        return 1;
    };
    try{

        std::string weightsPath;
        std::string imagePath;
        std::string mode;
        bool useBatchNorm=false;

        weightsPath=arg[1];
        imagePath=arg[2];
        mode= (argc>=4)?arg[3]:"cpu";
        if (argc>=7){
            if(std::string(arg[6])=="weighted"){
                config.weightBlending=true;
            }
            else if(std::string(arg[6])=="uniform"){
                config.weightBlending=false;
            }
            else{
                throw std::invalid_argument("Invalid weight blending option");
            }
        }
        if (argc>=6){
            try{
                config.stride=std::stoi(arg[5]);
            }
            catch(const std::exception& e){
                throw std::invalid_argument("Invalid stride value");
            }
        }
    
        if (argc>=5 ){
            if(std::string(arg[4])!="bn"){
                throw std::invalid_argument("Invalid architecture");
            }
            useBatchNorm=true;
        }

        if (mode != "cpu" && mode != "cuda") {
            throw std::invalid_argument("Invalid device");
        }

        bool useCuda=(mode=="cuda");

        cv::Mat image=cv::imread(imagePath,cv::IMREAD_COLOR);

        if(image.empty()){
            throw std::runtime_error("Cannot load image: "+imagePath);
        }
        Predictor predictor(weightsPath,useCuda,useBatchNorm);

        AnalysisConfig config;
        config.use_batch_norm = useBatchNorm;

        auto result=analyzeImage(predictor,image,config);

        std::filesystem::path outputDir="outputs/predictions";
        std::filesystem::create_directories(outputDir);
        auto maskPath=outputDir/"mask.png";
        auto overlayPath=outputDir/"overlay.png";
        auto originalPath=outputDir/"original.png";
        auto buildingsPath=outputDir/"buildings.json";
        bool mask_bool=cv::imwrite(maskPath.string(), result.mask);
        if(!mask_bool){
            throw std::runtime_error("Cannot save mask image: "+maskPath.string());
        }
        bool overlay_bool=cv::imwrite(overlayPath.string(), result.overlay);
        if(!overlay_bool){
            throw std::runtime_error("Cannot save overlay image: "+overlayPath.string());
        }
        bool original_bool=cv::imwrite(originalPath.string(), image);
        if(!original_bool){
            throw std::runtime_error("Cannot save original image: "+originalPath.string());
        }
        exportBuildingsJson(result.buildings,image.size(),buildingsPath.string());
        std::cout << "Image size: "
          << image.cols << "x"
          << image.rows << '\n';

        std::cout << "Device: " << mode << '\n';

        std::cout << "Buildings found: "<< result.buildings.size() << '\n';
        std::cout << "Analysis completed successfully\n";
    }
    catch(const std::exception& e){
        std::cerr<<"Error: "<<e.what()<<std::endl;
        return 1;
    }

    return 0;
}