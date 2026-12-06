#include "ConturExtractor.h"

#include <opencv2/imgproc.hpp>
#include <numbers>
#include <algorithm>
#include <stdexcept>
#include <cmath>
std::vector<BuildingCandidate> extractBuildings(const cv::Mat& mask,double minArea){
    if (!std::isfinite(minArea) || minArea < 0.0) {
        throw std::invalid_argument("minArea must be a non-negative finite value.");
    }
    if (mask.empty() || mask.type() != CV_8UC1) {
        throw std::invalid_argument("Input mask must be a non-empty single-channel 8-bit image.");
    }

    std::vector<std::vector<cv::Point>> contours;

    cv::findContours(mask,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);

    std::vector<BuildingCandidate> buildings;

    for (const auto& contur:contours){
        if (contur.size() < 3) {
            continue;
        }
        double area =cv::contourArea(contur);

        if (area < minArea || area <= 0.0) {
            continue;
        }
        
        double perimeter=cv::arcLength(contur,true);
        auto bbox = cv::boundingRect(contur);
        double aspectRatio =static_cast<double>(bbox.width)/bbox.height;
        double compactness=4.0*std::numbers::pi*area/(perimeter*perimeter);
        double extent = (area) / static_cast<double>(bbox.area());
        if (perimeter <= 0.0 ||bbox.width <= 0 ||bbox.height <= 0) {
            continue;
        }
        BuildingCandidate building;

        building.id=static_cast<int>(buildings.size())+1;
        building.contour=contur;
        building.boundingBox=bbox;
        building.area=area;
        building.perimeter=perimeter;
        building.aspectRatio=aspectRatio;
        building.extent=extent;
        building.compactness=compactness;

        buildings.push_back(building);
        
    }
    return buildings;
}