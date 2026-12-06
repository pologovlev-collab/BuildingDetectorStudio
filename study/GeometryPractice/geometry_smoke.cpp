#include <opencv2/core.hpp>
#include "ConturExtractor.h"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>

using namespace std::filesystem;
cv::Mat mask =cv::Mat::zeros(256,256,CV_8UC1);

cv::rectangle(mask,cv::Rect(20,20,60,40),cv::Scalar(255),cv::FILLED);
cv::rectangle(mask,cv::Rect(120,30,80,60),cv::Scalar(255),cv::FILLED);
cv::rectangle(mask,cv::Rect(40,130,100,50),cv::Scalar(255),cv::FILLED);


mask.at<uchar>(220,200)=255;
auto buildings = extractBuildings(mask, 20.0);

cv::Mat visualization;

cv::cvtColor(mask,visualization,cv::COLOR_GRAY2BGR);

std::vector<std::vector<cv::Point>> contours;

for (const auto& building:buildings){
    contours.push_back(building.contours);
}

cv::drawContours(visualization,contours,-1,cv::Scalar(0,255,0),2);


for (const auto& building:buildings){
    cv::rectangle(visualization,building.boundingBox,cv::Scalar(255,0,0),1);
}

std::filesystem::create_directory("outputs/geometry");
cv::imwrite("outputs/geometry/contours.png",visualization);
cv::imwrite("outputs/geometry/mask.png",mask);