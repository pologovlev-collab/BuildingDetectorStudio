#pragma once
#include <torch/torch.h>
#include "DoubleConv.h"
#include "UNet.h"

torch::Tensor loadImage(const std::string& path);
torch::Tensor loadMask(const std::string& path);