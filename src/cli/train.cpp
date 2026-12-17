#include "Trainer.h"
#include "BuildingDataset.h"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
namespace {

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
    void reportSources(const std::vector<TileSample>& samples, const std::string& split) {
        std::map<std::string, size_t> counts;
        for (const auto& s : samples) ++counts[sourceName(s)];
        for (auto& [source, n] : counts) std::cout << split << '/' << source << ": " << n << '\n';
    }

    std::vector<std::string> csvFields(const std::string& line) {
        std::vector<std::string> fields;
        std::string field;
        bool quoted = false;
        for (size_t i = 0; i < line.size(); ++i) {
            char c = line[i];
            if (c == '"') {
                if (quoted && i + 1 < line.size() && line[i + 1] == '"') { field += '"'; ++i; }
                else quoted = !quoted;
            } else if (c == ',' && !quoted) { fields.push_back(field); field.clear(); }
            else if (c != '\r' || quoted) field += c;
        }
        if (quoted) throw std::runtime_error("Invalid CSV quoting");
        fields.push_back(field);
        return fields;
    }
    struct Inventory {
        std::unordered_set<std::string> trainPositive, valPositive;
    };
    Inventory verifyInventory(const fs::path& manifest, const std::vector<TileSample>& train,
                            const std::vector<TileSample>& val) {
        std::ifstream in(manifest);
        if (!in) throw std::runtime_error("Cannot read manifest");
        std::string line;
        if (!std::getline(in, line)) throw std::runtime_error("Empty manifest");
        auto header = csvFields(line);
        if (header.size() != 16 || header[0] != "file" || header[1] != "split" || header[2] != "source" ||
            header[6] != "sha256_rgb" || header[7] != "building_pixels")
            throw std::runtime_error("Unexpected manifest header");
        std::unordered_set<std::string> namesTrain, namesVal, hashes;
        std::map<std::string, uint64_t> positives;
        Inventory result;
        while (std::getline(in, line)) {
            auto f = csvFields(line);
            if (f.size() != header.size()) throw std::runtime_error("Invalid manifest row: " + line);
            if (f[1] != "train" && f[1] != "val" && f[1] != "test") throw std::runtime_error("Unknown split: " + f[1]);
            if (f[6].size() != 64 || !hashes.insert(f[6]).second) throw std::runtime_error("Duplicate or invalid RGB hash in manifest");
            size_t used = 0;
            auto pixels = std::stoull(f[7], &used);
            if (used != f[7].size() || pixels > 256ull * 256ull) throw std::runtime_error("Invalid building pixel count");
            if (f[0].rfind(f[2] + "_", 0) != 0) throw std::runtime_error("Unexpected source filename: " + f[0]);
            if (f[1] == "test") continue;
            auto& names = f[1] == "train" ? namesTrain : namesVal;
            auto& positiveNames = f[1] == "train" ? result.trainPositive : result.valPositive;
            if (!names.insert(f[0]).second) throw std::runtime_error("Duplicate manifest filename: " + f[0]);
            if (pixels) positiveNames.insert(f[0]);
            positives[f[1] + "/" + f[2]] += pixels;
        }
        if (in.bad()) throw std::runtime_error("Manifest read error");
        auto verify = [](const auto& samples, const auto& names, const std::string& split) {
            if (samples.size() != names.size()) throw std::runtime_error("Manifest/file count mismatch: " + split);
            for (const auto& s : samples)
                if (!names.contains(fs::path(s.image_path).filename().string()))
                    throw std::runtime_error("Unlisted image: " + s.image_path);
        };
        verify(train, namesTrain, "train"); verify(val, namesVal, "val");
        for (const std::string source : {"whu", "whu_satellite", "loveda", "openearthmap", "hot_building"})
            if (!positives["train/" + source]) throw std::runtime_error("Missing positive training data: " + source);
        for (const std::string source : {"whu", "loveda", "openearthmap", "hot_building"})
            if (!positives["val/" + source]) throw std::runtime_error("Missing positive validation data: " + source);
        std::cout << "Manifest and train/val file inventory: OK\n";
        return result;
    }
    std::vector<TileSample> smokeSubset(const std::vector<TileSample>& samples, size_t perSource,
                                    const std::unordered_set<std::string>& positives) {
        std::map<std::string, std::vector<TileSample>> groups;
        for (const auto& s : samples) groups[sourceName(s)].push_back(s);
        std::mt19937 rng(42);
        std::vector<TileSample> selected;
        auto isPositive = [&](const auto& s) { return positives.contains(fs::path(s.image_path).filename().string()); };
        for (auto& [source, group] : groups) {
            std::shuffle(group.begin(), group.end(), rng);
            size_t n = std::min(perSource, group.size());
            if (std::none_of(group.begin(), group.begin() + n, isPositive)) {
                auto it = std::find_if(group.begin() + n, group.end(), isPositive);
                if (it != group.end()) std::iter_swap(group.begin(), it);
            }
            selected.insert(selected.end(), group.begin(), group.begin() + n);
        }
        return selected;
    }

    std::string datasetId(const fs::path& manifest, const std::vector<TileSample>& train,
                        const std::vector<TileSample>& val, bool smoke) {
        std::ifstream in(manifest, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot read manifest");
        uint64_t h = 14695981039346656037ull;
        auto feed = [&](unsigned char b) { h = (h ^ b) * 1099511628211ull; };
        char buffer[65536];
        while (in.read(buffer, sizeof(buffer)) || in.gcount() > 0)
            for (std::streamsize i = 0; i < in.gcount(); ++i) feed(static_cast<unsigned char>(buffer[i]));
        if (in.bad()) throw std::runtime_error("Manifest read error");
        for (const auto* group : {&train, &val}) {
            feed(0xff);
            for (const auto& s : *group) {
                for (unsigned char c : s.image_path) feed(c);
                feed(0);
                for (unsigned char c : s.mask_path) feed(c);
                feed(0);
            }
        }
        return (smoke ? "smoke-" : "full-") + std::to_string(h);
    }
} 
int main(int argc, char** argv) {
    try {
        TrainConfig config;
        config.batch_size = 8;
        config.num_epochs = 40;
        config.learning_rate = 0.001;
        config.use_batch_norm = true;
        config.augmentation.enabled = true;
        config.require_cuda = true;
        config.output_dir = "outputs/mixed_v3";
        bool smoke = false, explicitOutput = false, explicitEpochs = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto value = [&]() -> std::string {
                if (++i >= argc) throw std::runtime_error("Missing argument after " + arg);
                return argv[i];
            };
            if (arg == "--smoke") smoke = true;
            else if (arg == "--resume") config.resume = true;
            else if (arg == "--adaptive") config.adaptive_lr = true;
            else if (arg == "--output") { config.output_dir = value(); explicitOutput = true; }
            else if (arg == "--epochs") { config.num_epochs = std::stoi(value()); explicitEpochs = true; }
            else if (arg == "--batch-size") config.batch_size = std::stoi(value());
            else if (arg == "--stop-after") config.stop_after_batches = std::stoi(value());
            else if (arg == "--help") {
                std::cout << "bds_train [--smoke] [--resume] [--adaptive] [--epochs N] [--batch-size N] [--output DIR] [--stop-after N (smoke only)]\n";
                return 0;
            } else throw std::runtime_error("Unknown argument: " + arg);
        }
        if (config.stop_after_batches != 0 && !smoke) throw std::runtime_error("--stop-after is for smoke only");
        if (smoke) {
            if (!explicitOutput) config.output_dir = "outputs/mixed_v3_smoke";
            if (!explicitEpochs) config.num_epochs = 2;
            config.checkpoint_every_batches = 10;
        }
        if (!torch::cuda::is_available()) throw std::runtime_error("CUDA unavailable");
        const fs::path root = "data/prepared";
        if (!fs::is_regular_file(root / "COMPLETE")) throw std::runtime_error("Dataset preparation is not complete");
        auto train = collectReady(root / "train");
        auto val = collectReady(root / "val");
        auto inventory = verifyInventory(root / "manifest.csv", train, val);
        if (smoke) { train = smokeSubset(train, 32, inventory.trainPositive); val = smokeSubset(val, 32, inventory.valPositive); }
        reportSources(train, "train"); reportSources(val, "val");
        config.dataset_id = datasetId(root / "manifest.csv", train, val, smoke);
        trainModel(train, val, config);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
