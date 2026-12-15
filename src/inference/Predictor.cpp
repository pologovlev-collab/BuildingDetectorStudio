#include "Predictor.h"
#include "BuildingDataset.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <stdexcept>
#include "ModelConfig.h"
#include "InferenceConfig.h"

namespace{
    std::vector<int> generatePositions(
    int length,
    int tileSize,
    int stride
    ){
        std::vector<int> positions;
        if (length <= tileSize) {
            positions.push_back(0);
            return positions;
        }
        for (int pos =0;pos<length;pos+=stride){
            if (pos + tileSize > length){
                pos = length - tileSize;
            }
            positions.push_back(pos);
        }
        return positions;

    }
    cv::Mat createWeightWindow(int tileSize){
        if (tileSize <= 0) {
            throw std::invalid_argument("Tile size must be positive");
        }
        cv::Mat weightWindow(tileSize, tileSize, CV_32FC1);
        for (int i = 0; i < tileSize; i++) {
            for ( int j =0;j<tileSize;j++){
                float weight = (0.1f + 0.9f*(1.0f -std::abs(2*i/(tileSize-1.0f)-1.0f))) *
                              (0.1f + 0.9f*(1.0f -std::abs(2*j/(tileSize-1.0f)-1.0f)));
                weightWindow.at<float>(i, j) = weight;
            }
    }
        return weightWindow;
    }
}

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

cv::Mat Predictor::predictProbabilities(const cv::Mat &image, const InferenceConfig& config)
{
    if (image.empty() || image.type() != CV_8UC3)
    {
        throw std::runtime_error("Invalid image");
    }
    constexpr int tileSize = bds::kTileSize;
    if (config.stride >=1 && config.stride > tileSize)
    {
        throw std::runtime_error("Invalid stride");
    }
    std::vector<int> xPositions = generatePositions(image.cols, tileSize, config.stride);
    std::vector<int> yPositions = generatePositions(image.rows, tileSize, config.stride);

    if(config.weightBlending){
        cv::Mat weightWindow = createWeightWindow(tileSize);
    }
    else{
        cv::Mat weightWindow = cv::Mat::ones(tileSize, tileSize, CV_32FC1);
    }

    cv::Mat probablities = cv::Mat::zeros(image.rows, image.cols, CV_32FC1);
    for (int y : yPositions)
    {

        for (int x : xPositions)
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
    if (config.weightBlending) {
        cv::Mat weightSum = cv::Mat::zeros(image.rows, image.cols, CV_32FC1);
        for (int y : yPositions) {
            for (int x : xPositions) {
                int width = std::min(tileSize, image.cols - x);
                int height = std::min(tileSize, image.rows - y);
                cv::Rect region(x, y, width, height);
                cv::Mat weightRegion = weightWindow(cv::Rect(0, 0, width, height));
                cv::Mat destination = weightSum(region);
                weightRegion.copyTo(destination);
                
            }
        }
        cv::divide(probablities, weightSum, probablities);
    }
    return probablities;
}

