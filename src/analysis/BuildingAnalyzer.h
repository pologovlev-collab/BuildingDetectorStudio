#pragma once

#include <opencv2/core.hpp>
#include "BuildingCandidate.h"
#include <vector>
#include "InferenceConfig.h"
#include "MaskPostprocessor.h"

class Predictor;

struct AnalysisConfig{
    double threshold = 0.5;
    double minArea = 20.0;
    bool use_batch_norm = false;
    InferenceConfig inference;
    MaskMode maskMode = MaskMode::Raw;
};

struct AnalysisResult{
    cv::Mat probabilities;
    cv::Mat mask;
    cv::Mat overlay;
    std::vector<BuildingCandidate>buildings;

};

AnalysisResult analyzeImage(Predictor& predictor,const cv::Mat& image,const AnalysisConfig& config);