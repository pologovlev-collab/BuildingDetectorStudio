#include "Predictor.h"
#include "BuildingDataset.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <stdexcept>
#include "ModelConfig.h"

Predictor::Predictor(const std::string &weightsPath, bool useCuda, bool useBatchNorm)
    : device_(useCuda ? torch::kCUDA : torch::kCPU),model_(useBatchNorm)
{
    if (useCuda && !torch::cuda::is_available())
    {
        throw std::runtime_error("CUDA is not available");
    }
    torch::load(model_, weightsPath, torch::Device(torch::kCPU));
    model_->to(device_);
    model_->eval();
};
cv::Mat Predictor::predictTile(const cv::Mat &tile)
{

    if (tile.empty() || tile.rows != bds::kTileSize  || tile.cols != bds::kTileSize || tile.type() != CV_8UC3)
    {
        throw std::runtime_error("Invalid tile");
    }
    torch::NoGradGuard noGrad;

    auto tensor = imageToTensor(tile).unsqueeze(0).to(device_);
    auto logits = model_->forward(tensor);
    auto probabilities = torch::sigmoid(logits);

    if (probabilities.sizes() != torch::IntArrayRef({1, 1, bds::kTileSize, bds::kTileSize}))
    {
        throw std::runtime_error("Unexpected output shape");
    }

    auto probabilityTensor = probabilities
                                 .squeeze(0)
                                 .squeeze(0)
                                 .to(torch::kCPU)
                                 .contiguous();
    cv::Mat result(tile.rows, tile.cols, CV_32FC1, probabilityTensor.data_ptr<float>());

    return result.clone();
}

cv::Mat Predictor::predictProbabilities(const cv::Mat &image)
{
    if (image.empty() || image.type() != CV_8UC3)
    {
        throw std::runtime_error("Invalid image");
    }
    constexpr int tileSize = bds::kTileSize;

    cv::Mat probablities = cv::Mat::zeros(image.rows, image.cols, CV_32FC1);
    for (int y = 0; y < image.rows; y += tileSize)
    {
        for (int x = 0; x < image.cols; x += tileSize)
        {
            int width = std::min(tileSize, image.cols - x);
            int height = std::min(tileSize, image.rows - y);
            cv::Rect region(x, y, width, height);
            cv::Mat tile = image(region);
            cv::Mat padded;

            cv::copyMakeBorder(
                tile,
                padded,
                0,
                tileSize - height,
                0,
                tileSize - width,
                cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);

            cv::Mat predicted = predictTile(padded);
            cv::Mat cropped = predicted(cv::Rect(0, 0, width, height));
            cv::Mat destination = probablities(region);
            cropped.copyTo(destination);
        }
    }
    return probablities;
}