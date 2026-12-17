#include "Predictor.h"
#include "BuildingDataset.h"
#include "Metrics.h"
#include "MaskPostprocessor.h"

#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <iostream>
#include <algorithm>
#include <random>
#include <map>
#include <stdexcept>
#include <cmath>

namespace fs = std::filesystem;
namespace{
    
    std::vector<TileSample> collectReady(const fs::path& split) {
        std::vector<TileSample> samples;
        for (const auto& entry : fs::directory_iterator(split / "image")) {
            if (!entry.is_regular_file() || entry.path().extension() != ".png") continue;
            auto mask = split / "label" / entry.path().filename();
            if (!fs::is_regular_file(mask)) throw std::runtime_error("Missing mask: " + mask.string());
            samples.push_back({0, 0, mask.string(), entry.path().string()});
        }
        std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) { return a.image_path < b.image_path; });
        if (samples.empty()) throw std::runtime_error("Empty split: " + split.string());
        return samples;
    }
    std::string sourceName(const TileSample& s) {
        auto stem = fs::path(s.image_path).stem().string();
        auto pos = stem.rfind('_');
        if (pos == std::string::npos) throw std::runtime_error("Unexpected prepared filename: " + stem);
        return stem.substr(0, pos);
    }
    std::map<std::string, std::vector<TileSample>> groupBySource(const std::vector<TileSample>& samples,int limit = -1) {
        std::map<std::string, std::vector<TileSample>> groups;
        for (const auto& s : samples) groups[sourceName(s)].push_back(s);

        std::mt19937 rng(42);
        for(auto&[source, group]:groups){
            std::shuffle(group.begin(), group.end(), rng);
            if(limit > 0 && group.size() > static_cast<size_t>(limit)){
                group.resize(limit);
            }
        }
        return groups;
    }
    InferenceConfig makeProfile(const std::string& name){
        InferenceConfig config;
        if(name=="baseline"){
            config.stride=256;
            config.weightBlending=false;

        }
        else if(name=="overlap"){
  
            config.weightBlending=false;

        }
        else if(name=="weighted"){

        }
        else if(name=="tta"){

            config.useTTA=true;
        }
        else if(name=="multiscale"){
 
            config.scales={0.5, 1.0, 1.5};
  
        }
        else if(name=="maximum"){
            config.scales={0.5, 1.0, 1.5};
            config.useTTA=true;
        }
        else{
            throw std::invalid_argument("Unknown profile name: " + name);
        }
        return config;
    }
    MorphologyConfig makeMorphology(const std::string& name){
        MorphologyConfig config;
        if(name=="raw"){
            config.enabled=false;
  
        }
        else if(name=="clean"){
            config.enabled=true;

        }
        else if(name=="component"){
            config.enabled=true;

            config.openingIterations=0;
            config.closingIterations=0;
            config.minComponentPixels=20;
        }
        else{
            throw std::invalid_argument("Unknown morphology name: " + name);
        }
        return config;
    }
    struct Trial{
        double threshold;
        std::string name;
        MorphologyConfig morphology;

        std::map<std::string, SegmentationMetrics> metrics;
    };
    std::vector<Trial> generateTrials(const std::vector<double>& thresholds,
        const std::vector<std::string>& modes){
        std::vector<Trial> trials;
        for(double threshold:thresholds){
            for(const auto& mode:modes){
                Trial trial;
                trial.threshold=threshold;
                trial.name=mode;
                trial.morphology=makeMorphology(mode);
                trials.push_back(trial);
                
            }
        }

        return trials;
    }

}


int main(int argc, char* argv[]) {
    if (argc != 4 && argc != 6) {
        std::cerr
            << "Usage: bds_evaluate val limit profile\n"
            << "Usage: bds_evaluate test limit profile threshold morphology\n";
        return 1;
    }

    try {
        std::string split = argv[1];

        if ((split == "val" && argc != 4) ||
            (split == "test" && argc != 6) ||
            (split != "val" && split != "test")) {
            throw std::invalid_argument("Invalid arguments");
        }

        size_t pos;
        int limit = std::stoi(argv[2], &pos);

        if (pos != std::string(argv[2]).size() || limit < 0) {
            throw std::invalid_argument("Invalid limit");
        }

        std::string profile = argv[3];

        InferenceConfig config = makeProfile(profile);
        std::vector<double> thresholds = {
            0.30, 0.35, 0.40, 0.45, 0.50,
            0.55, 0.60, 0.65, 0.70
        };

        std::vector<std::string> modes = {
            "raw", "clean", "component"
        };

        if (split == "test") {
            double threshold = std::stod(argv[4], &pos);

            if (pos != std::string(argv[4]).size() ||
                !std::isfinite(threshold) ||
                threshold < 0.0 || threshold > 1.0) {
                throw std::invalid_argument("Invalid threshold");
            }

            thresholds = {threshold};
            modes = {argv[5]};
        }

        auto trials = generateTrials(thresholds, modes);

        if (!fs::is_regular_file("data/prepared/COMPLETE")) {
            throw std::runtime_error("Dataset preparation is incomplete");
        }

        auto samples = collectReady(
            fs::path("data/prepared") / split
        );

        auto groups = groupBySource(samples, limit);

        Predictor predictor("outputs/mixed_v3_dice/unet_best.pt",true,true);
        
        for (const auto& [source, group] : groups) {
            std::cerr << "Evaluating " << source
                      << ": " << group.size() << " images\n";

            for (const auto& sample : group) {
                cv::Mat image = cv::imread(
                    sample.image_path, cv::IMREAD_COLOR
                );

                cv::Mat target = cv::imread(
                    sample.mask_path, cv::IMREAD_UNCHANGED
                );

                if (image.empty() || target.empty()) {
                    throw std::runtime_error(
                        "Cannot load sample: " + sample.image_path
                    );
                }

                cv::Mat probabilities =
                    predictor.predictProbabilities(image, config);

                for (auto& trial : trials) {
                    cv::Mat mask = createBinaryMask(
                        probabilities,
                        trial.threshold,
                        trial.morphology
                    );

                    auto metrics = calculateMaskMetrics(target, mask);

                    trial.metrics[source] += metrics;
                    trial.metrics["ALL"] += metrics;
                }
            }

            std::cerr << source << " completed\n";
        }

        std::cout<< "profile,split,source,threshold,morphology,"
            << "tp,fp,fn,precision,recall,dice,iou\n";

        for (const auto& trial : trials) {
            for (const auto& [source, metrics] : trial.metrics) {
                std::cout
                    << profile << ','
                    << split << ','
                    << source << ','
                    << trial.threshold << ','
                    << trial.name << ','
                    << metrics.tp << ','
                    << metrics.fp << ','
                    << metrics.fn << ','
                    << calculatePrecision(metrics) << ','
                    << calculateRecall(metrics) << ','
                    << calculateDice(metrics) << ','
                    << calculateIoU(metrics) << '\n';
            }
        }
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
