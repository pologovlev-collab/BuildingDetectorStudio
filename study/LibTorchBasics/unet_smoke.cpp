#include "DoubleConv.h"

int main(){
    torch::Tensor input=torch::rand({1,3,64,64});
    DoubleConvImpl double_conv(3,32);
    auto output=double_conv.forward(input);

    std::cout<<"Input shape: "<<input.sizes()<<std::endl;
    std::cout<<"Output shape: "<<output.sizes()<<std::endl;
    return 0;
}