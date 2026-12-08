#include "ContourExtractor.h"
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <iostream>
#include "BuildingExporter.h"

using namespace std::filesystem;
int main()
{
    cv::Mat mask = cv::imread(
        "data/whu/raw/val/label/val_3.tif",
        cv::IMREAD_GRAYSCALE);
    if (mask.empty())
    {
        throw std::runtime_error("Could load mask");
    }

    cv::threshold(mask, mask, 0, 255, cv::THRESH_BINARY);

    auto buildings = extractBuildings(mask, 20.0);

    cv::Mat visualization;

    cv::cvtColor(mask, visualization, cv::COLOR_GRAY2BGR);

    std::vector<std::vector<cv::Point>> contours;

    for (const auto &building : buildings)
    {
        contours.push_back(building.contour);
    }

    cv::drawContours(visualization, contours, -1, cv::Scalar(0, 255, 0), 2);

    for (const auto &building : buildings)
    {
        cv::rectangle(visualization, building.boundingBox, cv::Scalar(255, 0, 0), 1);
        cv::polylines(
            visualization,
            building.polygon,
            true,
            cv::Scalar(0, 0, 255),
            2);
        cv::circle(
            visualization,
            cv::Point(cvRound(building.center.x), cvRound(building.center.y)),
            3,
            cv::Scalar(0, 0, 255),
            cv::FILLED);
    }

    std::filesystem::create_directories("outputs/geometry");

    exportBuildingsJson(buildings, mask.size(), "outputs/geometry/buildings.json");
    for (const auto &building : buildings)
    {
        std::cout << "Building: " << building.id
                  << " | Contour points: "
                  << building.contour.size()
                  << " | Polygon points: "
                  << building.polygon.size()
                  << std::endl;
    }
    cv::imwrite("outputs/geometry/contours.png", visualization);
    cv::imwrite("outputs/geometry/mask.png", mask);

    return 0;
}