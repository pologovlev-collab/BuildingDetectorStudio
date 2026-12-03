#include <torch/torch.h>
#include <vector>
struct SegmentationMetrics {
    int64_t tp=0;
    int64_t fp=0;
    int64_t fn=0;
};
std::vector<double> metrics(torch::Tensor target, torch::Tensor output);