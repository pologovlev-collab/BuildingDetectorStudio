#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
struct MorphologyConfig{
    bool enabled=false;
    int openingKernelSize=3;
    int closingKernelSize=3;
    int openingIterations=1;
    int closingIterations=1;
    int minComonentPixels=0;
}

cv::Mat postprocessMask(const cv::Mat& mask,const MorphologyConfig& config);