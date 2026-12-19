#pragma once
#include <torch/torch.h>
#include "DoubleConv.h"

struct BDSUnetImpl : torch::nn::Module {
    DoubleConv enc1{nullptr};
    DoubleConv enc2{nullptr};
    DoubleConv enc3{nullptr};
    DoubleConv bottleneck{nullptr};

    DoubleConv dec3{nullptr};
    DoubleConv dec2{nullptr};
    DoubleConv dec1{nullptr};
    torch::nn::Conv2d final_conv{nullptr};
    torch::nn::MaxPool2d pool{nullptr};
    torch::nn::ConvTranspose2d up1{nullptr};
    torch::nn::ConvTranspose2d up2{nullptr};
    torch::nn::ConvTranspose2d up3{nullptr};
    BDSUnetImpl(bool useBatchNorm=false);
    torch::Tensor forward(torch::Tensor x);
};

TORCH_MODULE(BDSUnet);