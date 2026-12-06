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
 

        Trainconfig config;

        config.batch_size=8;
        config.num_epochs=50;
        config.learning_rate=0.001;
        config.output_dir="outputs/full_30_epochs";
        trainModel(trainSamles, validSamples, config);
    } catch (const std::exception& e){
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}