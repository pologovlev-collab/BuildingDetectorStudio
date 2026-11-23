#pragma once
#include <torch/torch.h>

struct DoubleConvImpl : torch::nn::Module{

    torch::nn::Conv2d conv{nullptr};
    torch::nn::Conv2d conv2{nullptr};
    DoubleConvImpl(int64_t in_channels, int64_t out_channels);
    torch::Tensor forward(torch::Tensor x);
};
TORCH_MODULE(DoubleConv);