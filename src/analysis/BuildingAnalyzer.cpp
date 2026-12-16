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
    if (!std::isfinite(config.threshold) ||
        config.threshold < 0.0 ||
        config.threshold > 1.0) {

        throw std::invalid_argument("Invalid threshold");
    }

    AnalysisResult result;

    result.probabilities =predictor.predictProbabilities(image,config.inference);

    // Далее формируем маску,
    cv::compare(
        result.probabilities,
        cv::Scalar(config.threshold),
        result.mask,
        cv::CMP_GT
    );

    result.mask = postprocessMask(result.mask, config.morphology);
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