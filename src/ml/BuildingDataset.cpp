#include <iostream>
#include "BuildingDataset.h"
#include <opencv2/core.hpp>
#include<opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>

torch::Tensor loadImage(const std::string& path){
    cv::Mat image=cv::imread(path,cv::IMREAD_COLOR);
    if(image.empty()){
        throw std::runtime_error("Cannot load image: " + path);
    }
    if(!image.isContinuous()){
        image=image.clone();
    }
    cv::cvtColor(image,image,cv::COLOR_BGR2RGB);
    auto tanser=torch::from_blob(image.data,{image.rows,image.cols,3},torch::kByte).clone();
    tansor=tansor.permute({2,0,1}).contiguous();
    tensor=tensor.to(torch::kFloat32)/255.0;
    return tensor;
    
}
torch::Tensor loadMask(const std::string& path){
    cv::Mat mask=cv::imread(path,cv::IMREAD_GRAYSCALE);
    if(mask.empty()){
        std::cerr<<"Failed to load"<<path<<std::endl;
        return torch::Tensor();
    }
    if(!mask.isContinuous()){
        mask=mask.clone();
    }
    auto tensor=torch::from_blob(mask.data,{mask.rows,mask.cols},torch::kByte).clone();
    tensor=tensor.unsqueeze(0);
    tensor=(tensor>0).to(torch::kFloat32);
    

    tansor=tansor.to(torch::kFloat32)
    return tensor;
}
