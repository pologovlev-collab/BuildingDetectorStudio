#pragma once
#include <string>
#include <vector>
#include <random>
#include "BuildingDataset.h"
#include "UNet.h"
#include "Augmentation.h"

struct TrainConfig {
    int batch_size = 4;
    int num_epochs = 4;
    double learning_rate = 0.001;
    int seed = 42;
    std::string output_dir = "outputs";
    bool use_batch_norm = false;
    AugmentationConfig augmentation;
    bool require_cuda = true;
    bool resume = false;
    bool adaptive_lr = false; 
    int checkpoint_every_batches = 500;
    int stop_after_batches = 0;
    std::string dataset_id;
};
struct EpochResult
{
    double loss;
    double dice;
    double iou;
};

struct Batch
{
    torch::Tensor images;
    torch::Tensor masks;
};


void trainModel(const std::vector<TileSample>& trainSamples,
                const std::vector<TileSample>& valSamples,
                const TrainConfig& config);
                
EpochResult validate(
    BDSUnet& model, 
    const std::vector<TileSample>& valSamples,
    size_t batchSize,
    const torch::Device& device);

Batch loadBatch(
    const std::vector<TileSample>& samples,
    size_t start,
    size_t end,
    const torch::Device& device,
    const AugmentationConfig* augmentation = nullptr,
    std::mt19937* rng = nullptr);
