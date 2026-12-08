#include"Predictor.h"
#include"BuildingDataset.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <stdexcept>

Predictor::Predictor(const std::string&vweightsPath,bool useCuda)
    : device_(useCuda ? torch::kCUDA : torch::kCPU){
        if (useCuda && !torch::cuda::is_available()) {
            throw std::runtime_error("CUDA is not available");
        }
        torch::load(model_, weightsPath,torch::Device(torch::kCPU));
        model_->to(device_);
        model_->eval();
    };
cv::Mat Predictor::predictTile(const cv::Mat& tile){

    if(tile.empty()||tile.rows!=256||tile.cols!=256||tile.type()!=CV_8UC3){
        throw std::runtime_error("Invalid tile");
    }
    torch::NoGradGuard no_grad;

    auto tensor=imageToTensor(tile).unsqueeze(0).to(device_);
    auto logits=model_->forward(tensor);
    auto probabilities=torch::sigmoid(logits);

    if(probabilities.sizes()!=torch::IntArrayRef({1,1,256,256})){
        throw std::runtime_error("Unexpected output shape");
    }
  
    probabilities=probabilities.squeeze(0);

  
    probabilities=probabilities.to(torch::kCPU);

  
    auto new_tensor=probabilities.squeeze(0).squeeze(0).to(torch::kCPU).contiguous();
    cv::Mat result(new_tensor.size(0),new_tensor.size(1),CV_32FC1,new_tensor.data_ptr<float>());
  
    return result.clone();
}