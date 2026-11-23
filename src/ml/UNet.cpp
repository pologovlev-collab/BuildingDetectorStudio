
#include "UNet.h"
#include <torch/torch.h>

BDSUnetImpl::BDSUnetImpl(){
    enc1=register_module("enc1",torch::nn::Conv2d(torch::nn::Conv2dOptions(3,32,3).padding(1)));
    enc2=register_module("enc2",torch::nn::Conv2d(torch::nn::Conv2dOptions(32,64,3).padding(1)));
    enc3=register_module("enc3",torch::nn::Conv2d(torch::nn::Conv2dOptions(64,128,3).padding(1)));
    bottleneck=register_module("bottleneck",torch::nn::Conv2d(torch::nn::Conv2dOptions(128,256,3).padding(1)));
    pool=register_module("pool",torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2)));
    up3=register_module("up3",torch::nn::ConvTranspose2d(torch::nn::ConvTranspose2dOptions(256,128,2).stride(2)));
    up2=register_module("up2",torch::nn::ConvTranspose2d(torch::nn::ConvTranspose2dOptions(128,64,2).stride(2)));
    up1=register_module("up1",torch::nn::ConvTranspose2d(torch::nn::ConvTranspose2dOptions(64,32,2).stride(2)));
    dec3=register_module("dec3",torch::nn::Conv2d(torch::nn::Conv2dOptions(256,128,3).padding(1)));
    dec2=register_module("dec2",torch::nn::Conv2d(torch::nn::Conv2dOptions(128,64,3).padding(1)));
    dec1=register_module("dec1",torch::nn::Conv2d(torch::nn::Conv2dOptions(64,32,3).padding(1)));
    final_conv=register_module("final_conv",torch::nn::Conv2d(torch::nn::Conv2dOptions(32,1,1)));
};
torch::Tensor BDSUnetImpl::forward(torch::Tensor x){
    auto e1=enc1->forward(x);
    auto e2=enc2->forward(pool->forward(e1));
    auto e3=enc3->forward(pool->forward(e2));
    auto bottom=bottleneck->forward(pool->forward(e3));
    auto d3=up3->forward(bottom);
    d3=torch::cat({d3,e3},1);
    d3=dec3->forward(d3);
    auto d2=up2->forward(d3);
    d2=torch::cat({d2,e2},1);
    d2=dec2->forward(d2);
    auto d1=up1->forward(d2);
    d1=torch::cat({d1,e1},1);
    d1=dec1->forward(d1);
    auto output=final_conv->forward(d1);
    return output;
};