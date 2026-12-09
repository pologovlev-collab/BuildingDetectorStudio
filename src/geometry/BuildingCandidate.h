#pragma once
#include <vector>
#include "opencv2/core.hpp"

struct BuildingCandidate{
    int id=0;
    std::vector<cv::Point> contour;
    std::vector<cv::Point> polygon;

    cv::Point2d center;

    cv::Rect boundingBox;

    double area=0.0;
    double perimeter=0.0;
    double aspectRatio=0.0;
    double extent=0.0;
    double compactness=0.0;
    double solidity=0.0;
};