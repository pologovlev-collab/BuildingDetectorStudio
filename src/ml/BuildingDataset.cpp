#include <iostream>
#include "BuildingDataset.h"
#include <opencv2/core.hpp>
#include<opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>
#include <stdexcept>
#include <filesystem>
#include<random>
#include "ModelConfig.h"

namespace fs = std::filesystem;

torch::Tensor loadImage(const std::string& path){
    cv::Mat image=cv::imread(path,cv::IMREAD_COLOR);
    if(image.empty()){
        throw std::runtime_error("Cannot load image: " + path);
    }

    return imageToTensor(image);
    
}
torch::Tensor loadMask(const std::string& path){
    cv::Mat mask=cv::imread(path,cv::IMREAD_GRAYSCALE);
    if(mask.empty()){
        throw std::runtime_error("Cannot load mask: " + path);
    }
    if(!mask.isContinuous()){
        mask=mask.clone();
    }
    auto tensor=torch::from_blob(mask.data,{mask.rows,mask.cols},torch::kByte).clone();
    tensor=tensor.unsqueeze(0);
    tensor=(tensor>0).to(torch::kFloat32);
    
    return tensor;
}

torch::Tensor imageToTensor(const cv::Mat& image){
    if(image.empty()||image.type()!=CV_8UC3){
        throw std::runtime_error("Invalid image");
    }
    cv::Mat rgb;

    cv::cvtColor(image,rgb,cv::COLOR_BGR2RGB);
    if(!rgb.isContinuous()){
        rgb=rgb.clone();
    }

    auto tensor=torch::from_blob(rgb.data,
        {rgb.rows,rgb.cols,3},
        torch::kUInt8
        ).clone();
    tensor=tensor.permute({2,0,1}).contiguous();    
    return tensor.to(torch::kFloat32)/255.0;
}

std::vector<TileSample> collectSamples(const std::string& splitPath){
    fs::path imageDir=fs::path(splitPath)/"image";
    fs::path maskDir=fs::path(splitPath)/"label";
    std::vector<TileSample> samples;

    for (const auto& entry:fs::directory_iterator(imageDir)){
        for (int x=0 ;x<512; x+=bds::kTileSize){
            for (int y=0;y<512;y+=bds::kTileSize){
                if (entry.is_regular_file()){
                    std::string imagePath=entry.path().string();
                    std::string maskPath =(maskDir / entry.path().filename()).string();
                    if (!fs::is_regular_file(maskPath)) {
                        throw std::runtime_error("Mask not found: " + maskPath);
                    }
                    samples.push_back({x,y,maskPath,imagePath});
                }
            }
        }
    }
    if (samples.empty()){
        throw std::runtime_error("No samples found in the specified directory: " + splitPath);
    }

    return samples;
}

torch::Tensor loadImageTile(const TileSample& sample){
    auto image=loadImage(sample.image_path);
    int x=sample.x;
    int y=sample.y;
    if (x+bds::kTileSize>image.size(2)||y+bds::kTileSize>image.size(1)||x<0||y<0){
        throw std::runtime_error("Tile coordinates exceed image dimensions");
    }
    auto tile =image.slice(1,y,y+bds::kTileSize).slice(2,x,x+bds::kTileSize);
    return tile;
}

torch::Tensor loadMaskTile(const TileSample& sample){
    auto mask=loadMask(sample.mask_path);
    int x=sample.x;
    int y=sample.y;
    if (x+bds::kTileSize>mask.size(2)||y+bds::kTileSize>mask.size(1)||x<0||y<0){
        throw std::runtime_error("Tile coordinates exceed image dimensions");
    }
    auto tile =mask.slice(1,y,y+bds::kTileSize).slice(2,x,x+bds::kTileSize);
    return tile;
}
