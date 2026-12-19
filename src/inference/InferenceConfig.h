#pragma once
#include<vector>

struct InferenceConfig {
    int stride =128;
    bool weightBlending = true;
    std::vector<double> scales ={1.0};
    bool useTTA=false;
};

