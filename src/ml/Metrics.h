#pragma once
#include <torch/torch.h>
#include <vector>
#include <opencv2/core.hpp>
struct SegmentationMetrics {
    int64_t tp=0;
    int64_t fp=0;
    int64_t fn=0;
};

SegmentationMetrics& operator+=(SegmentationMetrics& lhs, const SegmentationMetrics& rhs);

SegmentationMetrics calculateMetrics(
    const torch::Tensor& target,
    const torch::Tensor& output
);

double calculateIoU(
    const SegmentationMetrics& metrics
);

double calculateDice(
    const SegmentationMetrics& metrics
);

double calculatePrecision(
    const SegmentationMetrics& metrics
);

double calculateRecall(
    const SegmentationMetrics& metrics
);

SegmentationMetrics calculateMaskMetrics(
    const cv::Mat& target,
    const cv::Mat& prediction
);