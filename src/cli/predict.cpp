#include "Predictor.h"
#include"BuildingAnalyzer.h"
#include "BuildingExporter.h"
#include<opencv2/imgcodecs.hpp>
#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <string>

int main (int argc, char * arg[]){
    if(argc<3||argc>10){
        std::cerr<<"Usage: bds_predict weights image [cpu|cuda] [bn|no-bn] [stride] [weighted|uniform] [single|multi] [plain|tta] [raw|clean]"<<std::endl;
        return 1;
    };
    try{
        AnalysisConfig config;

        std::string weightsPath;
        std::string imagePath;
        std::string mode;
        bool useBatchNorm=false;

        weightsPath=arg[1];
        imagePath=arg[2];
        mode= (argc>=4)?arg[3]:"cpu";

        if (argc>=5 ){
            if(std::string(arg[4])=="bn"){
                useBatchNorm=true;
            }
            else if(std::string(arg[4])=="no-bn"){
                useBatchNorm=false;
            }
            else{
                throw std::invalid_argument("Invalid batch norm option");
            }
        }

        if (argc>=6){
            try{
                config.inference.stride=std::stoi(arg[5]);
            }
            catch(const std::exception& e){
                throw std::invalid_argument("Invalid stride value");
            }
        }

        if (argc>=7){
            if(std::string(arg[6])=="weighted"){
                config.inference.weightBlending=true;
            }
            else if(std::string(arg[6])=="uniform"){
                config.inference.weightBlending=false;
            }
            else{
                throw std::invalid_argument("Invalid weight blending option");
            }
        }

        if (argc>=8){
            if(std::string(arg[7])=="single"){
                config.inference.scales={1.0};
            }
            else if(std::string(arg[7])=="multi"){
                config.inference.scales={0.5,1.0,1.5};
            }
            else{
                throw std::invalid_argument("Invalid scale option");
            }
        }

        if (argc>=9){
            if(std::string(arg[8])=="plain"){
                config.inference.useTTA=false;
            }
            else if(std::string(arg[8])=="tta"){
                config.inference.useTTA=true;
            }
            else{
                throw std::invalid_argument("Invalid TTA option");
            }
        }
        if(argc>=10){
            if(std::string(arg[9])=="raw"){
                config.maskMode = MaskMode::Raw;
            }
            else if(std::string(arg[9])=="clean"){
                config.maskMode = MaskMode::Clean;
            }
            else{
                throw std::invalid_argument("Invalid morphology option");
            }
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