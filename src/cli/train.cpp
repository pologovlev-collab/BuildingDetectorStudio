#include "Trainer.h"
#include "BuildingDataset.h"

#include <iostream>
#include <algorithm>
#include <random>
#include <exception>

int main()
{

    try
    {
        std::cout << "Collecting training samples..." << std::endl;
        auto trainSamples = collectSamples("data/whu/raw/train");
        auto valSamples = collectSamples("data/whu/raw/val");

        std::mt19937 generator(42);
        std::shuffle(trainSamples.begin(), trainSamples.end(), generator);
        std::shuffle(valSamples.begin(), valSamples.end(), generator);

        TrainConfig config;
        config.augmentation.enabled = true;
        config.use_batch_norm = true;
        config.batch_size = 8;
        config.num_epochs = 40;
        config.learning_rate = 0.001;
        config.output_dir = "outputs/mixed_v3";
        trainModel(trainSamples, valSamples, config);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}