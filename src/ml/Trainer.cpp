#include "Trainer.h"
#include "Metrics.h"
#include "UNet.h"

#include <torch/torch.h>
#include <algorithm>
#include <random>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <fstream>

Batch loadBatch(
    const std::vector<TileSample> &samples, 
    size_t start, size_t end, 
    const torch::Device &device,
    const AugmentationConfig *augmentation=nullptr,
    std::mt19937* rng=nullptr
){
    std::vector<torch::Tensor> imageTensors;
    std::vector<torch::Tensor> maskTensors;
    for (size_t i = start; i < end; ++i)
    {
        auto image = loadImageTile(samples[i]);
        auto mask = loadMaskTile(samples[i]);

        if(augmentation && rng){
            augmentSample(image, mask, *augmentation, *rng);
        }

        imageTensors.push_back(image);
        maskTensors.push_back(mask);
    }
    return Batch{
        torch::stack(imageTensors, 0).to(device),
        torch::stack(maskTensors, 0).to(device)};
}

void trainModel(
    const std::vector<TileSample> &trainSamples, 
    const std::vector<TileSample> &valSamples, 
    const TrainConfig &config)
{
    if (config.batch_size <= 0 ||
        config.num_epochs <= 0 ||
        config.learning_rate <= 0.0 ||
        !std::isfinite(config.learning_rate))
    {
        throw std::invalid_argument("Invalid training configuration");
    }

    if (trainSamples.empty() || valSamples.empty())
    {
        throw std::invalid_argument("Training samples are empty");
    }

    std::filesystem::create_directories(config.output_dir);

    double bestDice = -1.0;

    std::ofstream logFile(config.output_dir + "/metrics.csv");

    if (!logFile.is_open())
    {
        throw std::runtime_error("Failed to open log file for writing");
    }

    logFile << "epoch,train_loss,val_loss,dice,iou\n";

    const size_t batchSize = static_cast<size_t>(config.batch_size);

    auto samples = trainSamples;

    torch::manual_seed(config.seed);

    torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
    std::cout << "Using device: " << device << std::endl;
    BDSUnet model(config.use_batch_norm);
    model->to(device);

    torch::nn::BCEWithLogitsLoss criterion;

    torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(config.learning_rate));

    std::mt19937 rng(config.seed);
    std::mt19937 augmentationRng(config.seed + 1); 

    config.augmentation.enabled = true;

    for (int epoch = 0; epoch < config.num_epochs; ++epoch)
    {

        model->train();

        std::shuffle(samples.begin(), samples.end(), rng);
        double totalLoss = 0.0;
        size_t processed = 0;

        for (size_t start = 0; start < samples.size(); start += batchSize)
        {

            size_t end = std::min(start + batchSize, samples.size());

            auto batch = loadBatch(
                samples, 
                start, 
                end, 
                device,
                &config.augmentation,
                &augmentationRng
            );
            optimizer.zero_grad();
            auto outputs = model->forward(batch.images);
            auto loss = criterion(outputs, batch.masks);
            double lossValue = loss.item<double>();
            if (!std::isfinite(lossValue))
            {
                throw std::runtime_error("Training loss is not finite");
            }
            loss.backward();
            optimizer.step();

            size_t currentBatchSize = end - start;
            totalLoss += lossValue * currentBatchSize;
            processed += currentBatchSize;

            std::cout << "\rEpoch: "
                      << epoch + 1 << "/" << config.num_epochs
                      << " | Samples: "
                      << processed << "/" << samples.size()
                      << " | Loss: " << lossValue
                      << std::flush;
        }

        double meanLoss = totalLoss / processed;
        std::cout << "Epoch: " << epoch + 1 << ", Train Loss: " << meanLoss << std::endl;

        auto result = validate(model, valSamples, batchSize, device);
        std::cout << "Validation Loss: " << result.loss << ", Dice: " << result.dice << ", IoU: " << result.iou << std::endl;

        logFile << (epoch + 1) << "," << meanLoss << "," << result.loss << "," << result.dice << "," << result.iou << "\n";
        logFile.flush();

        if (std::isfinite(result.dice) && result.dice > bestDice)
        {
            bestDice = result.dice;

            torch::save(model, config.output_dir + "/unet_best.pt");
            std::cout << "Best model saved " << std::endl;
        }

        torch::save(model, config.output_dir + "/unet_last.pt");
    }
}

EpochResult validate(BDSUnet &model, const std::vector<TileSample> &valSamples, size_t batchSize, const torch::Device &device)
{
    model->eval();

    torch::NoGradGuard nograd;

    torch::nn::BCEWithLogitsLoss criterion;

    double totalLoss = 0.0;
    size_t processed = 0;

    SegmentationMetrics totalMetrics;

    for (size_t start = 0; start < valSamples.size(); start += batchSize)
    {
        size_t end = std::min(start + batchSize, valSamples.size());
        auto batch = loadBatch(valSamples, start, end, device);
        auto outputs = model->forward(batch.images);
        auto loss = criterion(outputs, batch.masks);

        double lossValue = loss.item<double>();

        if (!std::isfinite(lossValue))
        {
            throw std::runtime_error("Loss is not finite during validation");
        }
        size_t currentBatchSize = end - start;
        totalLoss += lossValue * currentBatchSize;
        processed += currentBatchSize;
        auto metrics = calculateMetrics(batch.masks, outputs);

        totalMetrics.tp += metrics.tp;
        totalMetrics.fp += metrics.fp;
        totalMetrics.fn += metrics.fn;
    }
    return EpochResult{
        totalLoss / processed,
        calculateDice(totalMetrics),
        calculateIoU(totalMetrics)};
};