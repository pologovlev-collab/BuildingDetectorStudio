#include <iostream>
#include "BuildingDataset.h"
#include <opencv2/core.hpp>
#include<opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>

torch::Tensor loadImage(const std::string& path){
    cv::Mat image=cv::imread(path,cv::IMREAD_COLOR)
    if(image.empty()){
        std::cerr<<"Failed to load"<<path<<std::endl;
        return torch::Tensor();
    }
    cv::cvtColor(image,image,cv::COLOR_BGR2RGB);
    auto tanser=torch::from_blob(image.data,{image.rows,image.cols,3},torch::kByte);
    tansor=tansor.permute({2,0,1});
    tensor.to(torch::kFloat32)/255.0;
    return tensor;
    
}
torch::Tensor loadMask(const std::string& path){
    cv::Mat mask=cv::imread(path,cv::IMREAD_GRAYSCALE);
    if(mask.empty()){
        std::cerr<<"Failed to load"<<path<<std::endl;
        return torch::Tensor();
    }
    auto tensor=torch::from_blob(mask.data,{mask.rows,mask.cols},torch::kByte);
    tensor=tensor.permute({0,1});

    tansor.to(torch::kFloat32)
    return tensor;
}
