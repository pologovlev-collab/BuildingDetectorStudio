#include <iostream>
#include "DoubleConv.h"
#include <torch/torch.h>

DoubleConvImpl::DoubleConvImpl(int64_t in_channels, int64_t out_channels){
    conv=register_module("conv",torch::nn::Conv2d(
    torch::nn::Conv2dOptions(in_channels, out_channels, 3)
        .padding(1)));
    conv2=register_module("conv2",torch::nn::Conv2d(
    torch::nn::Conv2dOptions(out_channels, out_channels, 3)
        .padding(1)));
};
torch::Tensor DoubleConvImpl::forward(torch::Tensor x) {
    x=conv->forward(x);
    x=torch::relu(x);
    x=conv2->forward(x);
    return torch::relu(x);
};

