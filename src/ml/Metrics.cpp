#include<torch/torch.h>
double LoU;
double Dice;
std::vector<double> metrics(torch::Tensor target, torch::Tensor output){
    if (target.sizes()!=output.sizes()){
        throw std::runtime_error("Target and output tensors must have the same shape.");
    }
    std::vector<double> result;
    auto probabilities =torch::sigmoid(output);
    auto targets = torch::sigmoid(target);
    auto prediction = probabilities > 0.5;
    auto truth =targets>=0.5;
    auto tp=(prediction&truth).sum().item<int64_t>();
    auto fp=(prediction&~truth).sum().item<int64_t>();
    auto fn=(~prediction&truth).sum().item<int64_t>();
    LoU=static_cast<double>(tp)/(tp+fp+fn);
    Dice=static_cast<double>(2*tp)/(2*tp+fp+fn);
    result.push_back(LoU);
    result.push_back(Dice);
    return result;
};
