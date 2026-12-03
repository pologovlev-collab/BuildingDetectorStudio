#include<torch/torch.h>
#include"Metrics.h"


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