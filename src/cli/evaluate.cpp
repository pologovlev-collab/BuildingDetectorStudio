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
            config.scales={1.0};
            config.useTTA=false;
        }
        else if(name=="overlap"){
            config.stride=128;
            config.weightBlending=false;
            config.scales={1.0};
            config.useTTA=false;
        }
        else if(name=="weighted"){
            config.stride=128;
            config.weightBlending=true;
            config.scales={1.0};
            config.useTTA=false;
        }
        else if(name=="tta"){
            config.stride=128;
            config.weightBlending=true;
            config.scales={1.0};
            config.useTTA=true;
        }
        else if(name=="multiscale"){
            config.stride=128;
            config.weightBlending=true;
            config.scales={0.5, 1.0, 1.5};
            config.useTTA=false;
        }
        else if(name=="maximum"){
            config.stride=128;
            config.weightBlending=true;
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
            config.minComponentPixels=0;
        }
        else if(name=="clean"){
            config.enabled=true;
            config.openingKernelSize=3;
            config.closingKernelSize=3;
            config.openingIterations=1;
            config.closingIterations=1;
            config.minComponentPixels=0;
        }
        else if(name=="component"){
            config.enabled=true;
            config.openingKernelSize=0;
            config.closingKernelSize=0;
            config.openingIterations=1;
            config.closingIterations=1;
            config.minComponentPixels=20;
        }
        else{
            throw std::invalid_argument("Unknown morphology name: " + name);
        }
        return config;
    }
    struct Trail{
        double threshold;
        std::string name;
        MorphologyConfig morphology;

        std::map<std::string, SegmentationMetrics> metrics;
    };
    std::vector<Trail> generateTrails(const std::vector<double>& thresholds,
        const std::vector<std::string>& profiles,
        const std::vector<std::string>& modes,
        int limit = -1){
        std::vector<Trail> trails;
        for(double threshold:thresholds){
            for(const auto& profile:profiles){
                for(const auto& mode:modes){
                    Trail trail;
                    trail.threshold=threshold;
                    trail.name=profile+"-"+mode;
                    trail.morphology=makeMorphology(mode);
                    trails.push_back(trail);
                }
            }
        }
        if(limit >= 0 && trails.size() > static_cast<size_t>(limit)){
            trails.resize(limit);
        }
        return trails;
    }

}



int main(int argc, char* argv[]) {
    if (argc !=3 && argc != 6) {
        std::cerr << "Usage: bds_evaluate val limit profile"<<std::endl<<
        "Usage: bds_evaluate test limit profile threshold morpholog" << std::endl;
        return 1;
    }
    try{
        std::vector<double> thresholds={0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70};
        std::vector<std::string> profiles={"baseline", "overlap", "weighted", "tta", "multiscale", "maximum"};
        std::vector<std::string> modes={"raw", "clean", "component"};
        std::vector<Trail> trails;
        if (argc == 3) {
            if (std::string(argv[1]) != "val") {
                throw std::invalid_argument("First argument must be 'val' when using 3 arguments");
            }
            if((!std::isfinite(std::stoi(argv[2])) || std::stoi(argv[2]) <= 0)){
                throw std::invalid_argument("Second argument must be a positive finite number when using 3 arguments");
            }
            trails=generateTrails(thresholds,profiles,modes,std::stoi(argv[2]));
        }
        if (argc == 6) {
            if (std::string(argv[1]) != "test") {
                throw std::invalid_argument("First argument must be 'test' when using 6 arguments");
            }
            if((!std::isfinite(std::stoi(argv[2])) || std::stoi(argv[2]) <= 0)){
                throw std::invalid_argument("Second argument must be a positive finite number when using 6 arguments");
            }
            if(std::find(profiles.begin(), profiles.end(), argv[3]) == profiles.end()){
                throw std::invalid_argument("Third argument must be one of the following: baseline, overlap, weighted, tta, multiscale, maximum");
            }
            if((!std::isfinite(std::stod(argv[4])) || std::stod(argv[4]) < 0.0 || std::stod(argv[4]) > 1.0)){
                throw std::invalid_argument("Fourth argument must be a finite number between 0.0 and 1.0 when using 6 arguments");
            }
            if(std::find(modes.begin(), modes.end(), argv[5]) == modes.end()){
                throw std::invalid_argument("Fifth argument must be one of the following: raw, clean, component");
            }
            trails=generateTrails({std::stod(argv[4])},{argv[3]},{argv[5]},std::stoi(argv[2]));
        }
        Predictor predictor("outputs/mixed_v3_dice/unet_best.pt", true, true);
        auto val = collectReady(fs::path("data/prepared") / "val");
        for(auto trail : trails) {
            InferenceConfig config = makeProfile(trail.name.substr(0, trail.name.find('-')));
            MorphologyConfig morphology = makeMorphology(trail.name.substr(trail.name.find('-') + 1));
            for (const auto& sample : val) {
                cv::Mat image = cv::imread(sample.image_path, cv::IMREAD_COLOR);
                cv::Mat mask = cv::imread(sample.mask_path, cv::IMREAD_GRAYSCALE);
                if (image.empty() || mask.empty()) {
                    throw std::runtime_error("Failed to load image or mask for sample: " + sample.image_path);
                }
                cv::Mat probabilities = predictor.predictProbabilities(image, config);
                cv::Mat binaryMask = createBinaryMask(probabilities, trail.threshold, morphology);
                SegmentationMetrics metrics = calculateMaskMetrics(mask, binaryMask);
                trail.metrics[sample.image_path] = metrics;
            }
            double totalIoU = 0.0;
            double totalDice = 0.0;
            double totalPrecision = 0.0;
            double totalRecall = 0.0;
            int count = 0;
            for (const auto& [path, metrics] : trail.metrics) {
                totalIoU += calculateIoU(metrics);
                totalDice += calculateDice(metrics);
                totalPrecision += calculatePrecision(metrics);
                totalRecall += calculateRecall(metrics);
                count++;
            }
            std::cout << "Trail: " << trail.name << ", Threshold: " << trail.threshold << "\n";
            std::cout << "Average IoU: " << (totalIoU / count) << "\n";
            std::cout << "Average Dice: " << (totalDice / count) << "\n";
            std::cout << "Average Precision: " << (totalPrecision / count) << "\n";
            std::cout << "Average Recall: " << (totalRecall / count) << "\n";
        }
    }
    catch (const std::exception& e) {
            std::cerr << "ERROR: " << e.what() << std::endl;
            return 1;
    }
    return 0;
}
