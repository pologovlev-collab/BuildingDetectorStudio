#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "Trainer.h"
#include "Metrics.h"
#include "BuildingDataset.h"
#include <ATen/CPUGeneratorImpl.h>
#include <torch/serialize.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <system_error>
#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
namespace {
struct State {
    int64_t epoch = 0;       
    int64_t next = 0;        
    int64_t best_epoch = 0;  
    double best_dice = -1;
    double loss_sum = 0;
    int64_t adaptive_from = -1;
    std::string history = "epoch,train_loss,val_loss,dice,iou\n";
};

std::string padded(int64_t v, int width) {
    std::ostringstream s;
    s << std::setfill('0') << std::setw(width) << v;
    return s.str();
}


void publish(const fs::path& tmp, const fs::path& target) {
#ifdef _WIN32
    if (!MoveFileExW(tmp.c_str(), target.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                "Cannot publish " + target.string());
#else
    fs::rename(tmp, target);
#endif
}
fs::path temporary(const fs::path& p) { return p.string() + ".tmp"; }
void writeText(const fs::path& target, const std::string& text) {
    auto tmp = temporary(target);
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << text;
    out.close();
    publish(tmp, target);
}
void copyAtomic(const fs::path& source, const fs::path& target) {
    auto tmp = temporary(target);
    fs::copy_file(source, tmp, fs::copy_options::overwrite_existing);
    publish(tmp, target);
}
fs::path epochWeights(const fs::path& dir, int64_t epoch) {
    return dir / "weights" / ("epoch_" + padded(epoch, 6) + ".pt");
}
std::vector<fs::path> checkpoints(const fs::path& dir) {
    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(dir)) {
        auto n = entry.path().filename().string();
        if (entry.is_regular_file() && n.starts_with("checkpoint_") && entry.path().extension() == ".pt")
            paths.push_back(entry.path());
    }
    std::sort(paths.begin(), paths.end(), std::greater<fs::path>());
    return paths;
}
std::string signature(const TrainConfig& c, size_t trainN, size_t valN) {
    const auto& a = c.augmentation;
    std::ostringstream s;
    s << std::setprecision(17) << "bds-checkpoint-v2|loss=bce0.5+batch-soft-dice0.5-smooth1|" << c.dataset_id << '|'
      << trainN << '|' << valN << '|' << bds::kTileSize << '|'
      << c.batch_size << '|' << c.seed << '|' << c.learning_rate << '|'
      << c.use_batch_norm << '|' << a.enabled << '|' << a.original_probability << '|'
      << a.horizontal_flip << '|' << a.vertical_flip << '|' << a.rotation << '|'
      << a.scale << '|' << a.brightness << '|' << a.contrast << '|'
      << a.saturation << '|' << a.noise << '|' << a.blur << '|' << 0.0;
    return s.str();
}
void saveCheckpoint(const fs::path& dir, BDSUnet& model, torch::optim::Adam& adam,
                    const State& s, const std::mt19937& rng, const std::string& sig) {
    torch::serialize::OutputArchive root;
    torch::serialize::OutputArchive m(root.compilation_unit()), o(root.compilation_unit());
    model->save(m);
    adam.save(o);
    root.write("model", m);
    root.write("optimizer", o);
    root.write("epoch", c10::IValue(s.epoch));
    root.write("next_sample", c10::IValue(s.next));
    root.write("best_epoch", c10::IValue(s.best_epoch));
    root.write("best_dice", c10::IValue(s.best_dice));
    root.write("loss_sum", c10::IValue(s.loss_sum));
    root.write("history", c10::IValue(s.history));
    root.write("adaptive_from_v3", c10::IValue(s.adaptive_from));
    root.write("signature", c10::IValue(sig));
    std::ostringstream stream;
    stream << rng;
    root.write("augmentation_rng", c10::IValue(stream.str()));
    root.write("cpu_rng", at::detail::getDefaultCPUGenerator().get_state(), true);
    auto path = dir / ("checkpoint_" + padded(s.epoch, 6) + "_" + padded(s.next, 12) + ".pt");
    auto tmp = temporary(path);
    root.save_to(tmp.string());
    publish(tmp, path);

    auto list = checkpoints(dir);
    for (size_t i = 2; i < list.size(); ++i) {
        std::error_code ec;
        fs::remove(list[i], ec);
        if (ec) std::cerr << "Cannot prune " << list[i] << ": " << ec.message() << '\n';
    }
    std::cout << "Checkpoint: " << path.string() << '\n';
}
State loadCheckpoint(const fs::path& path, BDSUnet& model, torch::optim::Adam& adam,
                     std::mt19937& rng, const torch::Device& device, const std::string& sig) {
    torch::serialize::InputArchive root, m, o;
    root.load_from(path.string(), device);
    c10::IValue v;
    root.read("signature", v);
    TORCH_CHECK(v.toStringRef() == sig, "Dataset/configuration changed; use a new output directory");
    State s;
    root.read("epoch", v); s.epoch = v.toInt();
    root.read("next_sample", v); s.next = v.toInt();
    root.read("best_epoch", v); s.best_epoch = v.toInt();
    root.read("best_dice", v); s.best_dice = v.toDouble();
    root.read("loss_sum", v); s.loss_sum = v.toDouble();
    root.read("history", v); s.history = v.toStringRef();
 
    if (root.try_read("adaptive_from_v3", v)) s.adaptive_from = v.toInt();
    else {
        if (root.try_read("adaptive_from_v2", v)) {
            TORCH_CHECK(v.toInt() < 0, "Active hybrid policy v2; explicit migration required");
        }
        if (root.try_read("adaptive_from_v1", v)) {
            TORCH_CHECK(v.toInt() < 0, "Active adaptive policy v1; explicit migration required");
        }
    }
    root.read("augmentation_rng", v);
    std::istringstream stream(v.toStringRef());
    TORCH_CHECK(static_cast<bool>(stream >> rng), "Invalid saved RNG state");
    root.read("model", m); model->load(m);
    root.read("optimizer", o); adam.load(o);
    torch::Tensor cpuState;
    root.read("cpu_rng", cpuState, true);
    auto gen = at::detail::getDefaultCPUGenerator();
    gen.set_state(cpuState.cpu());
    std::cout << "Resumed: " << path.string() << " | epoch " << s.epoch + 1
              << " | next sample " << s.next << '\n';
    return s;
}
void exportCompleted(const fs::path& dir, const State& s) {
    writeText(dir / "metrics.csv", s.history);
    if (s.epoch > 0) copyAtomic(epochWeights(dir, s.epoch), dir / "unet_last.pt");
    if (s.best_epoch > 0) copyAtomic(epochWeights(dir, s.best_epoch), dir / "unet_best.pt");
}

torch::Tensor segmentationLoss(const torch::Tensor& logits,
                               const torch::Tensor& masks) {
    auto bce = torch::nn::functional::binary_cross_entropy_with_logits(logits, masks);
    auto probabilities = torch::sigmoid(logits);
    auto intersection = (probabilities * masks).sum();
    constexpr double smooth = 1.0;
    auto dice = (2.0 * intersection + smooth) /
                (probabilities.sum() + masks.sum() + smooth);
    return 0.5 * bce + 0.5 * (1.0 - dice);
}

struct Schedule {
    double lr;
    int stale = 0;
    int cooldown = 0;
    std::string lrHistory;
};
Schedule scheduleFor(const State& state, double baseLr) {
    const double initialLr = baseLr * 0.5;
    const double minLr = baseLr * 0.03125;
    constexpr double delta = 0.002;
    constexpr int patience = 3;
    constexpr int cooldownEpochs = 1;
    Schedule plan{state.adaptive_from == 0 ? initialLr : baseLr};
    double reference = -1.0;
    std::istringstream input(state.history);
    std::ostringstream lrHistory;
    lrHistory << "epoch,learning_rate\n" << std::setprecision(17);
    std::string line;
    TORCH_CHECK(static_cast<bool>(std::getline(input, line)) &&
                line == "epoch,train_loss,val_loss,dice,iou", "Invalid checkpoint history header");
    int64_t epoch = 0;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        int64_t n;
        double trainLoss, valLoss, dice, iou;
        char a, b, c, d;
        TORCH_CHECK(static_cast<bool>(row >> n >> a >> trainLoss >> b >> valLoss >> c >> dice >> d >> iou) &&
                    a == ',' && b == ',' && c == ',' && d == ',' && n == ++epoch &&
                    std::isfinite(dice) && dice >= 0.0 && dice <= 1.0,
                    "Invalid checkpoint history row: ", line);
        
        lrHistory << n << ',' << plan.lr << '\n';
        if (state.adaptive_from < 0 || n <= state.adaptive_from) {
            reference = std::max(reference, dice);
            if (n == state.adaptive_from) plan.lr = initialLr;
            continue;
        }
        const bool improved = dice > reference + delta;
        if (improved) reference = dice;
        if (plan.cooldown > 0) {
            --plan.cooldown;
            plan.stale = 0;
            continue;
        }
        if (improved) plan.stale = 0;
        else if (plan.lr > minLr) ++plan.stale;
        if (plan.lr > minLr && plan.stale >= patience) {
            plan.lr = std::max(minLr, plan.lr * 0.5);
            plan.stale = 0;
            plan.cooldown = cooldownEpochs;
        }
    }
    TORCH_CHECK(epoch == state.epoch, "Checkpoint history/progress mismatch");
    plan.lrHistory = lrHistory.str();
    return plan;
}
void applyLr(torch::optim::Adam& adam, double lr) {
    for (auto& group : adam.param_groups()) group.options().set_lr(lr);
    adam.defaults().set_lr(lr);
}
void verifyModel(BDSUnet& model) {
    for (const auto& p : model->parameters())
        TORCH_CHECK(torch::isfinite(p).all().item<bool>(), "Non-finite model parameter");
    for (const auto& b : model->buffers())
        if (b.is_floating_point())
            TORCH_CHECK(torch::isfinite(b).all().item<bool>(), "Non-finite model buffer");
}
} 

Batch loadBatch(const std::vector<TileSample>& samples, size_t start, size_t end,
                const torch::Device& device, const AugmentationConfig* augmentation,
                std::mt19937* rng) {
    TORCH_CHECK(start < end && end <= samples.size(), "Invalid batch range");
    TORCH_CHECK((augmentation == nullptr) == (rng == nullptr), "Pass both augmentation and RNG");
    std::vector<torch::Tensor> images, masks;
    images.reserve(end - start); masks.reserve(end - start);
    constexpr int tileSize = bds::kTileSize;
    for (size_t i = start; i < end; ++i) {
        try {
            auto image = loadImage(samples[i].image_path);
            auto mask = loadMask(samples[i].mask_path);
            TORCH_CHECK(image.sizes() == torch::IntArrayRef({3, tileSize, tileSize}) && mask.sizes() == torch::IntArrayRef({1, tileSize, tileSize}), "Invalid sample shape");
            if (augmentation) augmentSample(image, mask, *augmentation, *rng);
            
            images.push_back(image); masks.push_back(mask);
        } catch (const std::exception& e) {
            throw std::runtime_error("Sample " + samples[i].image_path + ": " + e.what());
        }
    }
    return {torch::stack(images).to(device), torch::stack(masks).to(device)};
}

EpochResult validate(BDSUnet& model, const std::vector<TileSample>& samples,
                     size_t batchSize, const torch::Device& device) {
    TORCH_CHECK(!samples.empty() && batchSize > 0, "Empty validation or invalid batch size");
    model->eval();
    torch::NoGradGuard guard;
    double totalLoss = 0;
    SegmentationMetrics total{};
    for (size_t start = 0; start < samples.size(); start += batchSize) {
        size_t end = std::min(start + batchSize, samples.size());
        auto batch = loadBatch(samples, start, end, device);
        auto output = model->forward(batch.images);
        double loss = segmentationLoss(output, batch.masks).item<double>();
        TORCH_CHECK(std::isfinite(loss), "Non-finite validation loss");
        totalLoss += loss * (end - start);
        auto m = calculateMetrics(batch.masks, output);
        total.tp += m.tp; total.fp += m.fp; total.fn += m.fn;
    }
    return {totalLoss / samples.size(), calculateDice(total), calculateIoU(total)};
}

void trainModel(const std::vector<TileSample>& trainSamples,
                const std::vector<TileSample>& valSamples, const TrainConfig& config) {
    TORCH_CHECK(config.batch_size > 0 && config.num_epochs > 0 && config.checkpoint_every_batches > 0 &&
                std::isfinite(config.learning_rate) && config.learning_rate > 0 &&
                config.stop_after_batches >= 0, "Invalid training configuration");
    TORCH_CHECK(!trainSamples.empty() && !valSamples.empty(), "Empty train/validation");
    const bool cuda = torch::cuda::is_available();
    TORCH_CHECK(!config.require_cuda || cuda, "CUDA unavailable; refusing CPU training");
    const torch::Device device(cuda ? torch::kCUDA : torch::kCPU);
    const size_t bs = static_cast<size_t>(config.batch_size);
    const fs::path dir(config.output_dir);
    if (config.resume) {
        TORCH_CHECK(fs::is_directory(dir), "Resume directory does not exist");
    } else {
        TORCH_CHECK(!fs::exists(dir) || (fs::is_directory(dir) && fs::is_empty(dir)),
                    "Output directory is not empty. Use --resume or another --output");
        fs::create_directories(dir);
    }
    fs::create_directories(dir / "weights");
    const auto sig = signature(config, trainSamples.size(), valSamples.size());
    torch::manual_seed(config.seed);
    BDSUnet model(config.use_batch_norm);
    model->to(device);
    torch::optim::Adam adam(model->parameters(), torch::optim::AdamOptions(config.learning_rate));
    std::mt19937 augmentationRng(static_cast<unsigned>(config.seed) + 1u);
    State state;
    if (config.resume) {
        auto list = checkpoints(dir);
        TORCH_CHECK(!list.empty(), "No completed checkpoint found");
        state = loadCheckpoint(list.front(), model, adam, augmentationRng, device, sig);
    }
    TORCH_CHECK(state.epoch >= 0 && state.epoch <= config.num_epochs && state.next >= 0 &&
                static_cast<uint64_t>(state.next) <= trainSamples.size() &&
                (static_cast<size_t>(state.next) % bs == 0 || static_cast<size_t>(state.next) == trainSamples.size()) &&
                (state.epoch < config.num_epochs || state.next == 0) &&
                state.best_epoch >= 0 && state.best_epoch <= state.epoch &&
                std::isfinite(state.loss_sum) && std::isfinite(state.best_dice), "Invalid checkpoint progress");
    TORCH_CHECK(state.adaptive_from >= -1 && state.adaptive_from <= state.epoch + 1,
                "Invalid adaptive activation epoch");
    const bool activateAdaptive = config.adaptive_lr && state.adaptive_from < 0;
    if (activateAdaptive) {

        state.adaptive_from = state.epoch + (state.next > 0 ? 1 : 0);
    }
    auto plan = scheduleFor(state, config.learning_rate);
    applyLr(adam, plan.lr);
    exportCompleted(dir, state);
    writeText(dir / "learning_rates.csv", plan.lrHistory);
    if (!config.resume || activateAdaptive) saveCheckpoint(dir, model, adam, state, augmentationRng, sig);
    if (state.adaptive_from >= 0) {
        std::cout << "Adaptive LR v3 (Dice plateau only, no early stop) | starts at epoch " << state.adaptive_from + 1
                  << " | current lr=" << plan.lr << " | stale=" << plan.stale << " | cooldown=" << plan.cooldown << std::endl;
    }
    std::cout << "Device: " << device << " | train=" << trainSamples.size()
              << " | val=" << valSamples.size() << " | batch=" << bs << " | epochs=" << config.num_epochs
              << " | loss=0.5 BCE + 0.5 soft Dice" << '\n';
    size_t sessionBatches = 0, sessionSamples = 0;
    const auto sessionStart = Clock::now();
    for (; state.epoch < config.num_epochs;) {
        std::cout << "Epoch " << state.epoch + 1 << " | lr=" << plan.lr << std::endl;
        model->train();

        auto samples = trainSamples;
        std::seed_seq seed{static_cast<unsigned>(config.seed), static_cast<unsigned>(state.epoch)};
        std::mt19937 shuffleRng(seed);
        std::shuffle(samples.begin(), samples.end(), shuffleRng);
        for (size_t start = static_cast<size_t>(state.next); start < samples.size();) {
            size_t end = std::min(start + bs, samples.size());
            auto batch = loadBatch(samples, start, end, device, &config.augmentation, &augmentationRng);
            adam.zero_grad();
            auto logits = model->forward(batch.images);
            auto loss = segmentationLoss(logits, batch.masks);
            double value = loss.item<double>();
            TORCH_CHECK(std::isfinite(value), "Non-finite training loss");
            loss.backward();
            adam.step();
            state.loss_sum += value * (end - start);
            state.next = static_cast<int64_t>(end);
            ++sessionBatches;
            sessionSamples += end - start;
            size_t batchNo = (end + bs - 1) / bs;
            bool stop = config.stop_after_batches > 0 && sessionBatches >= static_cast<size_t>(config.stop_after_batches);
            if (batchNo == 1 || batchNo % 100 == 0 || end == samples.size() || stop) {
                double seconds = std::chrono::duration<double>(Clock::now() - sessionStart).count();
                double rate = sessionSamples / std::max(seconds, 0.001);
                double left = static_cast<double>(config.num_epochs - state.epoch - 1) * samples.size() + samples.size() - end;
                std::cout << "Epoch " << state.epoch + 1 << '/' << config.num_epochs
                          << " | " << end << '/' << samples.size() << " | loss=" << value
                          << " | lr=" << plan.lr << " | " << rate << " tiles/s | approx remaining " << left / rate / 3600 << " h (validation not forecast)" << std::endl;
            }
            if (batchNo % static_cast<size_t>(config.checkpoint_every_batches) == 0 || stop || end == samples.size()) {
                verifyModel(model);
                saveCheckpoint(dir, model, adam, state, augmentationRng, sig);
            }
            if (stop) {
                std::cout << "Intentional smoke stop; resume from saved checkpoint.\n";
                return;
            }
            start = end;
        }
        const double meanLoss = state.loss_sum / samples.size();
        auto result = validate(model, valSamples, bs, device);
        TORCH_CHECK(std::isfinite(result.loss) && std::isfinite(result.dice) && std::isfinite(result.iou),
                    "Non-finite validation metrics (check validation labels)");
        ++state.epoch;
        state.next = 0;
        state.loss_sum = 0;
        if (result.dice > state.best_dice) {
            state.best_dice = result.dice;
            state.best_epoch = state.epoch;
        }
        std::ostringstream row;
        row << std::setprecision(12) << state.epoch << ',' << meanLoss << ',' << result.loss
            << ',' << result.dice << ',' << result.iou << '\n';
        state.history += row.str();
        const double previousLr = plan.lr;
        plan = scheduleFor(state, config.learning_rate);
        applyLr(adam, plan.lr); 
        if (state.adaptive_from >= 0) {
            std::cout << "Scheduler | completed=" << state.epoch
                      << " | next lr=" << plan.lr << " | stale=" << plan.stale << " | cooldown=" << plan.cooldown;
            if (plan.lr != previousLr) std::cout << " | LR REDUCED";
            std::cout << std::endl;
        }
        verifyModel(model);
        auto weights = epochWeights(dir, state.epoch);
        auto tmp = temporary(weights);
        torch::save(model, tmp.string());
        publish(tmp, weights);

        saveCheckpoint(dir, model, adam, state, augmentationRng, sig);
        exportCompleted(dir, state);
        writeText(dir / "learning_rates.csv", plan.lrHistory);
        std::cout << "Completed epoch " << state.epoch << " | train loss=" << meanLoss
                  << " | val loss=" << result.loss << " | Dice=" << result.dice
                  << " | IoU=" << result.iou << " | best epoch=" << state.best_epoch << std::endl;
    }
    std::cout << "TRAINING COMPLETE | best Dice=" << state.best_dice << '\n';
}
