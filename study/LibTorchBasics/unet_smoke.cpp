#include "DoubleConv.h"
#include <iostream>

int main(){
    std::cerr << "STEP 1: main started" << std::endl;
    torch::Tensor input=torch::rand({1,3,64,64});
    std::cerr << "STEP 2: tensor created" << std::endl;
    DoubleConv double_conv(3,32);
    std::cerr << "STEP 3: DoubleConv created" << std::endl;
    auto output=double_conv->forward(input);
    std::cerr << "STEP 4: forward completed" << std::endl;

    std::cout<<"Input shape: "<<input.sizes()<<std::endl;
    std::cout<<"Output shape: "<<output.sizes()<<std::endl;
    auto loss=output.pow(2).mean();
    loss.backward();
    std::cout<<"Conv1 grad: "<<double_conv->conv->weight.grad().abs().mean()<<std::endl;
    std::cout<<"Conv2 grad: "<<double_conv->conv2->weight.grad().abs().mean()<<std::endl;
    return 0;
}