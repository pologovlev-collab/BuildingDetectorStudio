#pragma once
#include <opencv2/core.hpp>

enum class MaskMode {
    Raw,
    Clean,
    Component
};

void validMask(const cv::Mat &mask);

cv::Mat createBinaryMask(const cv::Mat &probabilities, double threshold,MaskMode mode);
