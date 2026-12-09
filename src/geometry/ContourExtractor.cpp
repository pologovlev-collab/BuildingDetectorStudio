#include "ContourExtractor.h"

#include <opencv2/imgproc.hpp>
#include <numbers>
#include <algorithm>
#include <stdexcept>
#include <cmath>
std::vector<BuildingCandidate> extractBuildings(const cv::Mat &mask, double minArea)
{
    if (!std::isfinite(minArea) || minArea < 0.0)
    {
        throw std::invalid_argument("minArea must be a non-negative finite value.");
    }
    if (mask.empty() || mask.type() != CV_8UC1)
    {
        throw std::invalid_argument("Input mask must be a non-empty single-channel 8-bit image.");
    }

    std::vector<std::vector<cv::Point>> contours;

    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<BuildingCandidate> buildings;

    for (const auto &contour : contours)
    {
        if (contour.size() < 3)
        {
            continue;
        }
        double area = cv::contourArea(contour);

        if (area < minArea || area <= 0.0)
        {
            continue;
        }

        double perimeter = cv::arcLength(contour, true);
        auto bbox = cv::boundingRect(contour);
        if (perimeter <= 0.0 || bbox.width <= 0 || bbox.height <= 0)
        {
            continue;
        }

        double aspectRatio = static_cast<double>(bbox.width) / bbox.height;
        double compactness = 4.0 * std::numbers::pi * area / (perimeter * perimeter);
        double extent = (area) / static_cast<double>(bbox.area());

        std::vector<cv::Point> polygon;
        double epsilon = std::min(0.01 * perimeter, 5.0);

        cv::approxPolyDP(contour, polygon, epsilon, true);
        if (polygon.size() < 3 || cv::contourArea(polygon) <= 0.0)
        {
            polygon = contour;
        }

        std::vector<cv::Point> hull;
        cv::convexHull(contour, hull);
        double hullArea = cv::contourArea(hull);
        double solidity = 0.0;
        if (hullArea > 0.0)
        {
            solidity = area / hullArea;
        }

        cv::Moments moments = cv::moments(contour);
        cv::Point2d center;
        if (std::abs(moments.m00) > 1e-9)
        {
            center.x = moments.m10 / moments.m00;
            center.y = moments.m01 / moments.m00;
        }
        else
        {
            center.x = bbox.x + bbox.width / 2.0;
            center.y = bbox.y + bbox.height / 2.0;
        }

        BuildingCandidate building;

        building.id = static_cast<int>(buildings.size()) + 1;
        building.contour = contour;
        building.boundingBox = bbox;
        building.area = area;
        building.perimeter = perimeter;
        building.aspectRatio = aspectRatio;
        building.extent = extent;
        building.compactness = compactness;
        building.solidity = solidity;
        building.polygon = polygon;
        building.center = center;
        buildings.push_back(building);
    }
    return buildings;
}