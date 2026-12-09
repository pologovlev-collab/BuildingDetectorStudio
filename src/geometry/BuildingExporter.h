#pragma once

#include "BuildingCandidate.h"
#include <string>

void exportBuildingsJson(
    const std::vector<BuildingCandidate>& buildings,
    const cv::Size& imageSize,
    const std::string& path
);

