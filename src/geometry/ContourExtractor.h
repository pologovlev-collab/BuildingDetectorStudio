#pragma once

#include "BuildingCandidate.h"

std::vector<BuildingCandidate> extractBuildings(const cv::Mat& mask,double minArea = 20.0);
