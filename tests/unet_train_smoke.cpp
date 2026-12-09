#include "UNet.h"
#include <iostream>

int main(){
    torch::Device device(
        torch::cuda::is_available()? torch::kCUDA:torch::kCPU
    );
    std::cout<<"Using device: "<<device<<std::endl;
    torch::manual_seed(42);

    torch::Tensor input=torch::rand({1,3,256,256});
    
    auto target=(input.select(1,0)>0.5).unsqueeze(1).to(torch::kFloat32);

    input=input.to(device);
    target=target.to(device);

    BDSUnet unet(true);
    unet->to(device);
    
    torch::nn::BCEWithLogitsLoss criteion;
    torch::optim::Adam optimizer(unet->parameters(),torch::optim::AdamOptions(0.001));
    for(int i=0;i<40;i++){
        optimizer.zero_grad();
        auto output=unet->forward(input);
        auto loss=criteion(output,target);
        loss.backward();
        optimizer.step();
        std::cout<<"Epoch: "<<i+1<<", Loss: "<<loss.item<float>()<<std::endl;
        std::cout << output.sizes() << std::endl;
    }
    
    std::cout<<"Input shape: "<<input.sizes()<<std::endl;
    std::cout<<"Target shape: "<<target.sizes()<<std::endl;
    

}