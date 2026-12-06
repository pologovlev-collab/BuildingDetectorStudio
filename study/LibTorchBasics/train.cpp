#include "Trainer.h"
#include "BuildingDataset.h"

#include <iostream>
#include <algorithm>
#include <random>
#include <exception>

int main(){

    try{
        std::cout << "Collecting training samples..." << std::endl;
        auto trainSamles=collectSamples("data/whu/raw/train");
        auto validSamples=collectSamples("data/whu/raw/val");

        std::mt19937 generator(42);
        std::shuffle(trainSamles.begin(), trainSamles.end(), generator);    
        std::shuffle(validSamples.begin(), validSamples.end(), generator);
        if (trainSamles.size()>256){
            trainSamles.resize(256);
        }
        if (validSamples.size()>256){
            validSamples.resize(256);
        }

        Trainconfig config;

        config.batch_size=4;
        config.num_epochs=4;
        config.learning_rate=0.001;
        config.output_dir="outputs/mini";
        trainModel(trainSamles, validSamples, config);
    } catch (const std::exception& e){
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}