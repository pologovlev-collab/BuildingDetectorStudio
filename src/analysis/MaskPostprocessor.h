#pragma once
#include <opencv2/core.hpp>

struct MorphologyConfig
{
    bool enabled = false;
    int openingKernelSize = 3;
    int closingKernelSize = 3;
    int openingIterations = 1;
    int closingIterations = 1;
    int minComponentPixels = 0;
};

cv::Mat postprocessMask(const cv::Mat &mask, const MorphologyConfig &config);
void validMask(const cv::Mat &mask);

cv::Mat createBinaryMask(const cv::Mat &mask, double threshold,const MorphologyConfig &config);
