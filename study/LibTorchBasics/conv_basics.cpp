#include <iostream>
#include <torch/torch.h>

int main(){
    torch::nn::Conv2d conv(
        torch::nn::Conv2dOptions(3,4,3).padding(1)
    );
    auto ten=torch::rand({1,3,8,8});
    auto output=conv->forward(ten);
    std::cout<<conv->weight;
    auto loss = output.pow(2).mean();
    loss.backward();

    std::cout << conv->weight.grad() << '\n';
}