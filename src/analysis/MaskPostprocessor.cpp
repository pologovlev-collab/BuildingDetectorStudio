#include "MaskPostprocessor.h"
#include <opencv2/imgproc.hpp>

namespace{
    cv::Mat removeSmallComponents(
    const cv::Mat& mask,
    int minPixels){
        cv::Mat labels, stats, centroids;
        int numLabels = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);

        cv::Mat resultMask =cv::Mat::zeros(mask.size(),mask.type());
        for (int label =1; label<numLabels;label++){
            int area =stats.at<int>(label,cv::CC_STAT_AREA);
            if (area >= minPixels){
                resultMask.setTo(255, labels == label);
            }
        }
        return resultMask;
    }
}


cv::Mat postprocessMask(const cv::Mat& mask, const MorphologyConfig& config) {
    if (!config.enabled) {
        return mask.clone();
    }
    
    if (mask.empty()) {
        return cv::Mat();
    }
    if (mask.type() != CV_8UC1) {
        throw std::invalid_argument("Input mask must be a single-channel 8-bit image.");
    }
    if ((config.openingKernelSize <= 0 || config.closingKernelSize <= 0)||
    (config.openingKernelSize % 2 == 0 || config.closingKernelSize % 2 == 0)||
    (config.openingKernelSize  < 1 || config.closingKernelSize > 15)||
    config.openingKernelSize>config.closingKernelSize) {
        throw std::invalid_argument("Kernel sizes must be positive integers.");
    }
    if ((config.openingIterations < 0 || config.closingIterations < 0)||
    ( config.closingIterations > 5)||
    (config.openingIterations>config.closingIterations)) {
        throw std::invalid_argument("Iterations must be non-negative integers.");
    }
    if (mask.at<uchar>(0, 0) != 0 && mask.at<uchar>(0, 0) != 255) {
        throw std::invalid_argument("Input mask must be binary (0 or 255).");
    }

    cv::Mat result= mask.clone();

    if(config.openingIterations>0){
        cv::Mat openingKernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(config.openingKernelSize, config.openingKernelSize));
        cv::morphologyEx(result, result, cv::MORPH_OPEN, openingKernel, cv::Point(-1, -1), config.openingIterations);
        cv::morphologyEx(result, result, cv::MORPH_CLOSE, openingKernel, cv::Point(-1, -1), config.closingIterations);
    }
    if(config.minComonentPixels>0){
        result=removeSmallComponents(result,config.minComonentPixels);
    }



    return result;

}
