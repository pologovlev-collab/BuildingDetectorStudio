#pragma once
#include <torch/torch.h>

struct DoubleConvImpl : torch::nn::Module{

    torch::nn::Conv2d conv{nullptr};
    torch::nn::Conv2d conv2{nullptr};

    torch::nn::BatchNorm2d bn1{nullptr};
    torch::nn::BatchNorm2d bn2{nullptr};

    DoubleConvImpl(
        int64_t in_channels,
        int64_t out_channels,
        bool useBatchNorm=false);
    torch::Tensor forward(torch::Tensor x);
};
TORCH_MODULE(DoubleConv);