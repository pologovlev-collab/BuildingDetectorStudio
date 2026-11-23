#include "UNet.h"
#include <iostream>

int main(){
    torch::Tensor input1=torch::rand({1,3,64,64});
    torch::Tensor input2=torch::rand({1,3,255,255});
    BDSUnet unet();

    auto output1=unet->forward(input1);
    auto output2=unet->forward(input2);

    std::cout<<"Input shape: "<<input1.sizes()<<std::endl;
    std::cout<<"Output shape: "<<output1.sizes()<<std::endl;
    std::cout<<"Input shape: "<<input2.sizes()<<std::endl;
    std::cout<<"Output shape: "<<output2.sizes()<<std::endl;
    return 0;
}