#include <iostream>
#include "DoubleConv.h"
#include <torch/torch.h>

DoubleConvImpl::DoubleConvImpl(int64_t in_channels, int64_t out_channels, bool useBatchNorm) {
    conv=register_module("conv",torch::nn::Conv2d(
    torch::nn::Conv2dOptions(in_channels, out_channels, 3)
        .padding(1)));
    conv2=register_module("conv2",torch::nn::Conv2d(
    torch::nn::Conv2dOptions(out_channels, out_channels, 3)
        .padding(1)));
    if (useBatchNorm) {
        bn1=register_module("bn1",torch::nn::BatchNorm2d(out_channels));
        bn2=register_module("bn2",torch::nn::BatchNorm2d(out_channels));
    }
};
torch::Tensor DoubleConvImpl::forward(torch::Tensor x) {
    x=conv->forward(x);
    
    if (bn1){
        x=bn1->forward(x);
    }
    x=torch::relu(x);
    x=conv2->forward(x);
    
    if (bn2){
        x=bn2->forward(x);
    } 
    x=torch::relu(x);
    return x;
};

