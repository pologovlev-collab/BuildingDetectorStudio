#pragma once
#include <torch/torch.h>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

struct TileSample{
    int x;
    int y;
    std::string mask_path;
    std::string image_path;
};

torch::Tensor loadImage(const std::string& path);
torch::Tensor loadMask(const std::string& path);

std::vector<TileSample> collectSamples(const std::string& splitPath);

torch::Tensor loadImageTile(const TileSample& sample);
torch::Tensor loadMaskTile(const TileSample& sample);
torch::Tensor imageToTensor(const cv::Mat& image);