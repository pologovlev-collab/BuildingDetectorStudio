#pragma once

#include <opencv2/core.hpp>
#include <string>
#include "UNet.h"
#include<vec>

class Predictor {
    public:
        explicit Predictor(
            const std::string& weightsPath,
            bool useCuda = false,
            bool useBatchNorm = false
        );
        cv::Mat predictProbabilities(const cv::Mat& image,const InferenceConfig& config);
    private:
            
        torch::Device device_;
        BDSUnet model_;

        cv::Mat predictTile(const cv::Mat& tile);
};


std::vector<int> generatePositions(
    int length,
    int tileSize,
    int stride
);

cv::Mat createWeightWindow(int tileSize);