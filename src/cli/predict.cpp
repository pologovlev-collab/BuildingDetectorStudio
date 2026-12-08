#include "Predictor.h"
#include"BuildingAnalyzer.h"
#include "BuildingExporter.h"
#include<opencv2/imgcodecs.hpp>
#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <string>

int main (int argc, char * arg[]){
    if(argc!=4 && argc!=3){
        std::cerr<<"Usage: bds_predict weights image [cpu|cuda]"<<std::endl;
        return 1;
    };
    try{

        std::string weightsPath;
        std::string imagePath;
        std::string mode;

        weightsPath=arg[1];
        imagePath=arg[2];
        mode= (argc==4)?arg[3]:"cpu";
        bool useCuda=(mode=="cuda")?true:false;
        cv::Mat image=cv::imread(imagePath,cv::IMREAD_COLOR);
        if(image.empty()){
            throw std::runtime_error("Cannot load image: "+imagePath);
        }
        Predictor predictor(weightsPath,useCuda);
        AnalysisConfig config;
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
        cv::imwrite(originalPath.string(), image);
        exportBuildingsJson(result.buildings,image.size(),buildingsPath.string());
    }
    catch(const std::exception& e){
        std::cerr<<"Error: "<<e.what()<<std::endl;
        return 1;
    }

    return 0;
}