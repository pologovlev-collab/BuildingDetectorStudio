#include "BuildingAnalyzer.h"
#include "Predictor.h"
#include "ContourExtractor.h"

#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <cmath>

AnalysisResult analyzeImage(
    Predictor& predictor,
    const cv::Mat& image,
    const AnalysisConfig& config
) {
    AnalysisResult result;

    result.probabilities =predictor.predictProbabilities(image,config.inference);

    result.mask =createBinaryMask(result.probabilities,config.threshold,config.morphology);
    // здания и визуализацию
    result.buildings=extractBuildings(
        result.mask,
        config.minArea
    );

    result.overlay = image.clone();
    result.overlay.setTo(
        cv::Scalar(0, 255, 0),
        result.mask
    );

    cv::addWeighted(
        image,
        0.65,
        result.overlay,
        0.35,
        0.0,
        result.overlay
    );

    for (const auto& building :result.buildings) {
        cv::polylines(
            result.overlay,
            building.polygon,
            true,
            cv::Scalar(0, 0, 255),
            2
        );
    }

    return result;
}