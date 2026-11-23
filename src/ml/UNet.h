#pragma once
#include <torch/torch.h>

struct BDSUnetImpl : torch::nn::Module {
    torch::nn::Conv2d enc1{nullptr};
    torch::nn::Conv2d enc2{nullptr};
    torch::nn::Conv2d enc3{nullptr};
    torch::nn::Conv2d dec1{nullptr};
    torch::nn::Conv2d dec2{nullptr};
    torch::nn::Conv2d dec3{nullptr};
    torch::nn::Conv2d bottleneck{nullptr};
    torch::nn::Conv2d final_conv{nullptr};
    torch::nn::MaxPool2d pool{nullptr};
    torch::nn::ConvTranspose2d up1{nullptr};
    torch::nn::ConvTranspose2d up2{nullptr};
    torch::nn::ConvTranspose2d up3{nullptr};
    BDSUnetImpl();
    torch::Tensor forward(torch::Tensor x);
};
TORCH_MODULE(BDSUnet);