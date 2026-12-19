#pragma once
#include <string>
#include <vector>
#include <random>
#include "BuildingDataset.h"
#include "UNet.h"
#include "Augmentation.h"

struct TrainConfig {
    int batch_size = 8;
    int num_epochs = 40;
    double learning_rate = 0.001;
    int seed = 42;
    std::string output_dir = "outputs/mixed_v3";
    bool use_batch_norm = true;
    AugmentationConfig augmentation;
    bool require_cuda = true;
    bool resume = false;
    bool adaptive_lr = false; 
    int checkpoint_every_batches = 500;
    int stop_after_batches = 0;
    std::string dataset_id;
};



void trainModel(const std::vector<TileSample>& trainSamples,const std::vector<TileSample>& valSamples,const TrainConfig& config);
                

