#include <iostream>
#include <torch/torch.h>

int main()
{
    torch::Tensor y = torch::tensor({10.0f});
    torch::Tensor x = torch::tensor({3.0f});
    torch::Tensor w = torch::tensor({1.0f}, torch::TensorOptions().requires_grad(true));
    torch::Tensor b = torch::tensor({1.0f}, torch::TensorOptions().requires_grad(true));
    auto result = w * x + b;
    auto loss = (result - y).pow(2);
    loss.backward();
    std::cout << "Prediction before: " << result << std::endl
              << "Loss before: " << loss << std::endl;
    std::cout << "Gradient w: " << w.grad() << std::endl
              << "Gradient b: " << b.grad() << std::endl;
    for (int i = 0; i < 21; i++)
    {
        {
            torch::NoGradGuard noGrad;
            w.sub_(0.01 * w.grad());

            b.sub_(0.01 * b.grad());
        }
        result = w * x + b;
        loss = (result - y).pow(2);
        if (i > 0)
        {
            w.grad().zero_();
            b.grad().zero_();
            loss.backward();
        }
    }
    std::cout << "w after: " << w << std::endl
              << "b after: " << b << std::endl;
    std::cout << "Prediction ater: " << result << std::endl
              << "Loss after: " << loss << std::endl;
    return 0;
}