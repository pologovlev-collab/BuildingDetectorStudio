#include <iostream>
#include "BuildingDataset.h"
#include <opencv2/core.hpp>
#include<opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>
#include <stdexcept>
#include <filesystem>
#include<random>
#include <algorithm>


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

    auto tensor=torch::from_blob(rgb.data,{rgb.rows,rgb.cols,3},torch::kUInt8).clone();
    tensor=tensor.permute({2,0,1}).contiguous();    
    return tensor.to(torch::kFloat32)/255.0;
}

std::vector<TileSample> collectReady(const fs::path& split) {
    std::vector<TileSample> samples;
    for (const auto& entry : fs::directory_iterator(split / "image")) {
        if (!entry.is_regular_file() || entry.path().extension() != ".png") continue;
        auto mask = split / "label" / entry.path().filename();
        if (!fs::is_regular_file(mask)) throw std::runtime_error("Missing mask: " + mask.string());
        samples.push_back({ mask.string(), entry.path().string()});
    }
    std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) { return a.image_path < b.image_path; });
    if (samples.empty()) throw std::runtime_error("Empty split: " + split.string());
    return samples;
}
std::string sourceName(const TileSample& s) {
    auto stem = fs::path(s.image_path).stem().string();
    auto pos = stem.rfind('_');
    if (pos == std::string::npos) throw std::runtime_error("Unexpected prepared filename: " + stem);
    return stem.substr(0, pos);
}