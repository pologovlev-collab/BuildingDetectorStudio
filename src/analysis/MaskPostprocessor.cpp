#include "MaskPostprocessor.h"
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include<cmath>
#include<vector>

namespace
{
    cv::Mat removeSmallComponents(
        const cv::Mat &mask,
        int minPixels)
    {
        cv::Mat labels, stats, centroids;
        int numLabels = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
        std::vector<unsigned char> keep(numLabels, 0);

        cv::Mat resultMask = cv::Mat::zeros(mask.size(), mask.type());
        for (int label = 1; label < numLabels; label++)
        {
            int area = stats.at<int>(label, cv::CC_STAT_AREA);
            if (area >= minPixels)
            {
                keep[label]=255;
            }
        }
        for (int y = 0; y < labels.rows; y++)
        {
            for (int x = 0; x < labels.cols; x++)
            {
                int label = labels.at<int>(y, x);
                if (keep[label])
                {
                    resultMask.at<unsigned char>(y, x) = keep[label];
                }
            }
        }
        return resultMask;
    }
}

void validMask(const cv::Mat &mask)
{
    if (mask.empty())
    {
        throw std::invalid_argument("Input mask is empty.");
    }
    if (mask.type() != CV_8UC1)
    {
        throw std::invalid_argument("Input mask must be a single-channel 8-bit image.");
    }

    cv::Mat nonZero, not255, invalidMask;

    cv::compare(mask, cv::Scalar(0), nonZero, cv::CMP_GT);
    cv::compare(mask, cv::Scalar(255), not255, cv::CMP_LT);

    cv::bitwise_and(nonZero, not255, invalidMask);

    if (cv::countNonZero(invalidMask) > 0)
    {
        throw std::invalid_argument("Input mask must contain only 0 and 255 values.");
    }
}

cv::Mat postprocessMask(const cv::Mat &mask, const MorphologyConfig &config)
{
    validMask(mask);

    if (!config.enabled){
        return mask.clone();
    }

    if ((config.openingKernelSize <= 0 || config.closingKernelSize <= 0) ||
        (config.openingKernelSize % 2 == 0 || config.closingKernelSize % 2 == 0) ||
        (config.openingKernelSize < 1 || config.closingKernelSize < 1)||
        (config.openingKernelSize > 15 || config.closingKernelSize > 15)){
        throw std::invalid_argument("Kernel sizes must be positive integers.");
    }
    if ((config.openingIterations < 0 || config.closingIterations < 0) ||
        (config.openingIterations > 5)||(config.closingIterations > 5)){
        throw std::invalid_argument("Iterations must be non-negative integers.");
    }
    if (config.minComponentPixels < 0){
        throw std::invalid_argument("minComponentPixels must be a non-negative integer.");
    }

    cv::Mat result = mask.clone();

    if (config.openingIterations > 0){
        cv::Mat openingKernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(config.openingKernelSize, config.openingKernelSize));
        cv::morphologyEx(result, result, cv::MORPH_OPEN, openingKernel, cv::Point(-1, -1), config.openingIterations);
    }
    if(config.closingIterations > 0){
        cv::Mat closingKernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(config.closingKernelSize, config.closingKernelSize));
        cv::morphologyEx(result, result, cv::MORPH_CLOSE, closingKernel, cv::Point(-1, -1), config.closingIterations);
    }
    if (config.minComponentPixels > 0){
        result = removeSmallComponents(result, config.minComponentPixels);
    }

    return result;
}

cv::Mat createBinaryMask(const cv::Mat &probabilities, double threshold,const MorphologyConfig &config){

    if (!std::isfinite(threshold) ||
        threshold < 0.0 ||
        threshold > 1.0) {

        throw std::invalid_argument("Invalid threshold");
    }
    if (probabilities.empty() || probabilities.type() != CV_32FC1) {
        throw std::invalid_argument("Probabilities must be a non-empty single-channel 32-bit float image.");
    }
    if (!cv::checkRange(probabilities, true, nullptr, -0.000001, 1.000001)) {
        throw std::invalid_argument("Invalid probabilities");
    }

    cv::Mat result;

    cv::compare(
        probabilities,
        cv::Scalar(threshold),
        result,
        cv::CMP_GT
    );

    result = postprocessMask(result, config);
    return result;
}