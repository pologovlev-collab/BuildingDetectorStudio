#include<torch/torch.h>
#include"Metrics.h"
#include<opencv2/core.hpp>
#include"MaskPostprocessor.h"

SegmentationMetrics calculateMetrics(const torch::Tensor& target,const torch::Tensor& output){
    if (target.sizes()!=output.sizes()){
        throw std::runtime_error("Target and output tensors must have the same shape.");
    }
    auto probabilities =torch::sigmoid(output);

    auto prediction = probabilities > 0.5;
    auto truth =target>=0.5;

    auto tp=(prediction&truth).sum().item<int64_t>();
    auto fp=(prediction&~truth).sum().item<int64_t>();
    auto fn=(~prediction&truth).sum().item<int64_t>();
    SegmentationMetrics metrics;
    metrics.tp=tp;
    metrics.fp=fp;
    metrics.fn=fn;
    return metrics;
}

double calculateIoU(const SegmentationMetrics& metrics){
    if (metrics.tp+metrics.fp+metrics.fn==0){
        return NAN;
    }
    
    return static_cast<double>(metrics.tp)/(metrics.tp+metrics.fp+metrics.fn);
}

double calculateDice(const SegmentationMetrics& metrics){
    if (metrics.tp+metrics.fp+metrics.fn==0){
        return NAN;
    }
    return static_cast<double>(2*metrics.tp)/(2*metrics.tp+metrics.fp+metrics.fn);
}

double calculatePrecision(const SegmentationMetrics& metrics){
    if (metrics.tp+metrics.fp==0){
        return NAN;
    }
    return static_cast<double>(metrics.tp)/(metrics.tp+metrics.fp);
}

double calculateRecall(const SegmentationMetrics& metrics){
    if (metrics.tp+metrics.fn==0){
        return NAN;
    }
    return static_cast<double>(metrics.tp)/(metrics.tp+metrics.fn);
}

SegmentationMetrics calculateMaskMetrics(const cv::Mat& target,const cv::Mat& prediction){
    if (target.size()!=prediction.size()){
        throw std::runtime_error("Target and prediction masks must have the same size.");
    }
    validMask(target);
    validMask(prediction);
    SegmentationMetrics metrics;
    
    cv::Mat intersection;
    cv::bitwise_and(target,prediction,intersection);
    metrics.tp=cv::countNonZero(intersection);
    metrics.fp=cv::countNonZero(prediction)-metrics.tp;
    metrics.fn=cv::countNonZero(target)-metrics.tp;
    return metrics;
}

SegmentationMetrics& operator+=(SegmentationMetrics& lhs, const SegmentationMetrics& rhs){
    lhs.tp+=rhs.tp;
    lhs.fp+=rhs.fp;
    lhs.fn+=rhs.fn;
    return lhs;
}