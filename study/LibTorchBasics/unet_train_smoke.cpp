#include "UNet.h"
#include <iostream>

int main(){
    torch::Tensor input=torch::rand({1,3,64,64});
    torch::manual_seed(42);
    auto target=(input.select(1,0)>0.5).unsqueeze(1).to(torch::kFloat32);
    BDSUnet unet;
    torch::nn::BCEWithLogitsLoss criteion;
    torch::optim::Adam optimizer(unet->parameters(),torch::optim::AdamOptions(0.001));
    for(int i=0;i<30;i++){
        optimizer.zero_grad();
        auto output=unet->forward(input);
        auto loss=criteion(output,target);
        loss.backward();
        optimizer.step();
        std::cout<<"Epoch: "<<i+1<<", Loss: "<<loss.item<float>()<<std::endl;
    }
    std::cout<<"Input shape: "<<input.sizes()<<std::endl;
    std::cout<<"Target shape: "<<target.sizes()<<std::endl;
    

}