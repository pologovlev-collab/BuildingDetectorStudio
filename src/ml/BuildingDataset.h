#pragma once
#include <torch/torch.h>
#include <string>

torch::Tensor loadImage(const std::string& path);
torch::Tensor loadMask(const std::string& path);