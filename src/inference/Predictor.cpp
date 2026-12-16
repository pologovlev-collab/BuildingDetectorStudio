#include "Predictor.h"
#include "BuildingDataset.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <stdexcept>
#include "ModelConfig.h"
#include "InferenceConfig.h"
#include <cmath>
#include<vector>

namespace{
    std::vector<int> generatePositions(
    int length,
    int tileSize,
    int stride
    ){
        if (tileSize <= 0 || stride <= 0 || stride > tileSize) {
            throw std::invalid_argument("Tile size and stride must be positive");
        }
        if (length <= 0) {
            throw std::invalid_argument("Length must be positive");
        }
        std::vector<int> positions;
        if (length <= tileSize) {
            positions.push_back(0);
            return positions;
        }
        for (int pos =0;pos<length-tileSize;pos+=stride){
            positions.push_back(pos);
        }
        if (positions.empty() || positions.back() + tileSize < length) {
            positions.push_back(length - tileSize);
        }
        return positions;

    }
    cv::Mat createWeightWindow(int tileSize){
        if (tileSize <= 1) {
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

cv::Mat Predictor::predictSingleScale(
    const cv::Mat& image,
    const InferenceConfig& config
){
    constexpr int tileSize = bds::kTileSize;
    if (config.stride > tileSize || config.stride < 1){
        throw std::runtime_error("Invalid stride");
    }
    std::vector<int> xPositions = generatePositions(image.cols, tileSize, config.stride);
    std::vector<int> yPositions = generatePositions(image.rows, tileSize, config.stride);
    cv::Mat weightWindow;
    if(config.weightBlending){
        weightWindow = createWeightWindow(tileSize);
    }
    else{
        weightWindow = cv::Mat::ones(tileSize, tileSize, CV_32FC1);
    }

    cv::Mat probablities = cv::Mat::zeros(image.rows, image.cols, CV_32FC1);
    cv::Mat weightSum = cv::Mat::zeros(image.rows, image.cols, CV_32FC1);

    for (int y : yPositions){

        for (int x : xPositions){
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
            cv::Mat predicted;
            if (config.useTTA){
                predicted = predictTileWithTTA(padded);
            }
            else{
                predicted = predictTile(padded);
            }

            cv::Mat cropped = predicted(cv::Rect(0, 0, width, height));


            cv::Mat croppedWeights = weightWindow(cv::Rect(0, 0, width, height));
            
            cv::Mat weighted =cropped.mul(croppedWeights);

            cv::Mat destination = probablities(region);
            destination += weighted;

            weightSum(region) += croppedWeights;
            
        }
    }
    double minWeight;
    cv::minMaxLoc(weightSum, &minWeight);
    if (minWeight <= 0.0){
        throw std::runtime_error("Weight sum contains non-positive values");
    }

    cv::divide(probablities, weightSum, probablities);
    return probablities;
}



cv::Mat Predictor::predictProbabilities(const cv::Mat &image, const InferenceConfig& config){
    if (image.empty() || image.type() != CV_8UC3){
        throw std::runtime_error("Invalid image");
    }
    if(config.scales.empty()){
        throw std::runtime_error("Scales vector is empty");
    }

    for (double scale : config.scales) {
        if (!std::isfinite(scale) || scale <= 0.25 || scale > 2.0) {
            throw std::runtime_error("Invalid scale value");
        }
    }

    cv::Mat probobilitySum = cv::Mat::zeros(image.rows, image.cols, CV_32FC1);
    for(double scale:config.scales){
        auto height = static_cast<int>(std::round(image.rows * scale));
        height = std::max(height, 1);
        auto width = static_cast<int>(std::round(image.cols * scale));
        width = std::max(width, 1);
        cv::Mat resizedImage;
        if(width == image.cols && height == image.rows){
            resizedImage = image;
        }
        else if(scale > 1.0){
            cv::resize(image, resizedImage, cv::Size(width, height), 0, 0, cv::INTER_LINEAR);
        }
        else {
            cv::resize(image, resizedImage, cv::Size(width, height), 0, 0, cv::INTER_AREA);
        }
        cv::Mat singleScaleProbabilities = predictSingleScale(resizedImage, config);
        
        if (singleScaleProbabilities.size() != image.size()) {
            cv::resize(
                singleScaleProbabilities,
                singleScaleProbabilities,
                image.size(),
                0, 0,
                scale < 1.0 ? cv::INTER_LINEAR : cv::INTER_AREA
            );
        }

        probobilitySum += singleScaleProbabilities;
    }

    return probobilitySum/static_cast<float>(config.scales.size());


}

cv::Mat Predictor::predictTileWithTTA(
    const cv::Mat& tile
){
    cv::Mat sum = predictTile(tile);
    const int flipCodes[] = {0, 1, -1};
    for(int flipCode : flipCodes){
        cv::Mat flippedTile;
        cv::flip(tile, flippedTile, flipCode);

        cv::Mat predictedFlipped = predictTile(flippedTile);

        cv::Mat predicted;
 
        cv::flip(predictedFlipped, predicted, flipCode);

        sum += predicted;
    }
    return sum/4.0f;
}
