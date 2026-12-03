#include <iostream>
#include "BuildingDataset.h"
#include <opencv2/core.hpp>
#include<opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>
#include <stdexcept>
#include <filesystem>
#include<random>

namespace fs = std::filesystem;

torch::Tensor loadImage(const std::string& path){
    cv::Mat image=cv::imread(path,cv::IMREAD_COLOR);
    if(image.empty()){
        throw std::runtime_error("Cannot load image: " + path);
    }
    if(!image.isContinuous()){
        image=image.clone();
    }
    cv::cvtColor(image,image,cv::COLOR_BGR2RGB);
    auto tensor=torch::from_blob(image.data,{image.rows,image.cols,3},torch::kByte).clone();
    tensor=tensor.permute({2,0,1}).contiguous();
    tensor=tensor.to(torch::kFloat32)/255.0;
    return tensor;
    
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

std::vector<TileSample> collectSapmles(const std::string& splitPath){
    fs::path imageDir=fs::path(splitPath)/"image";
    fs::path maskDir=fs::path(splitPath)/"label";
    std::vector<TileSample> samples;
    std::mt19937 generator(std::random_device{}());
    for (const auto& entry:fs::directory_iterator(imageDir)){
        for (int x=0 ;x<256; x+=256){
            for (int y=0;y<256;y+=256){
                if (entry.is_regular_file()){
                    std::string imagePath=entry.path().string();
                    std::string maskPath =maskDir / entry.path().filename();
                    samples.push_back({x,y,maskPath,imagePath});
                }
            }
        }
    }
    if (samples.empty()){
        throw std::runtime_error("No samples found in the specified directory: " + splitPath);
    }
    if (splitPath.find("train")!=std::string::npos){
        std::shuffle(samples.begin(),samples.end(),generator);
    }
    return samples;
}

torch::Tensor loadImageTile(const TileSample& sample){
    auto image=loadImage(sample.image_path);
    int x=sample.x;
    int y=sample.y;
    if (x+256>image.size(2)||y+256>image.size(1)){
        throw std::runtime_error("Tile coordinates exceed image dimensions");
    }
    auto title =image.slice(1,y,y+256).slice(2,x,x+256);
    return title;
}

torch::Tensor loadMaskTile(const TileSample& sample){
    auto mask=loadMask(sample.mask_path);
    int x=sample.x;
    int y=sample.y;
    if (x+256>mask.size(2)||y+256>mask.size(1)){
        throw std::runtime_error("Tile coordinates exceed image dimensions");
    }
    auto title =mask.slice(1,y,y+256).slice(2,x,x+256);
    return title;
}
