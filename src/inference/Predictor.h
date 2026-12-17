#pragma once

#include <opencv2/core.hpp>
#include <string>
#include "UNet.h"
#include<vector>
#include "InferenceConfig.h"

class Predictor {
    public:
        explicit Predictor(
            const std::string& weightsPath,
            bool useCuda = false,
            bool useBatchNorm = false
        );
        cv::Mat predictProbabilities(const cv::Mat& image,const InferenceConfig& config);
        cv::Mat predictProbabilities(const cv::Mat& image,const InferenceConfig& config = InferenceConfig());

    private:
        cv::Mat predictTileWithTTA(
            const cv::Mat& tile
        );
        torch::Device device_;
        BDSUnet model_;
        cv::Mat predictSingleScale(
            const cv::Mat& image,
            const InferenceConfig& config 
        );
        cv::Mat predictTile(const cv::Mat& tile);
};


