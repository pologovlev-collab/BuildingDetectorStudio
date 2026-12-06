#pragma once
#include "BuildingCandidate.h"

std::vector<BuildingCandidate> extractContours(const cv::Mat& mask, double minArea=20.0);