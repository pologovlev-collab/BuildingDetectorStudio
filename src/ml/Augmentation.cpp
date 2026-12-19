#include "Augmentation.h"
#include <torch/nn/functional/padding.h>
#include <torch/nn/functional/upsampling.h>
#include <torch/nn/functional/pooling.h>

namespace F= torch::nn::functional;
namespace {
    bool chance(double probability,std::mt19937& rng){
        std::bernoulli_distribution dist(probability);
        return dist(rng);
    }

    double randomDouble(double min,double max,std::mt19937& rng){
        std::uniform_real_distribution<double> dist(min, max);
        return dist(rng);
    }

    int randomInt(int min,int max,std::mt19937& rng){
        std::uniform_int_distribution<int> dist(min, max);
        return dist(rng);
    }

    void scaleSample(torch::Tensor& image,torch::Tensor& mask,double factor){
        int64_t originalSize = image.size(1);
        int64_t newSize = static_cast<int64_t>(originalSize * factor);

        image = F::interpolate(image.unsqueeze(0),
            F::InterpolateFuncOptions().size(std::vector<int64_t>{newSize, newSize}).mode(torch::kBilinear).align_corners(false)
        ).squeeze(0);

        mask = F::interpolate(mask.unsqueeze(0),
            F::InterpolateFuncOptions().size(std::vector<int64_t>{newSize, newSize}).mode(torch::kNearest)
        ).squeeze(0);

        if (newSize > originalSize){
            int64_t offset = (newSize - originalSize) / 2;

            image = image.slice(1, offset, offset + originalSize).slice(2, offset, offset + originalSize);

            mask = mask.slice(1, offset, offset + originalSize).slice(2, offset, offset + originalSize);
        }

        else if (newSize < originalSize){
            int64_t padBefore = (originalSize - newSize) / 2;
            int64_t padAfter = originalSize - newSize - padBefore;

            auto options = F::PadFuncOptions({ padBefore, padAfter, padBefore, padAfter}).mode(torch::kReflect);

            image = F::pad(image.unsqueeze(0), options).squeeze(0);

            mask = F::pad(mask.unsqueeze(0), options).squeeze(0);
        }

        image = image.clamp(0, 1);
    }
}



void augmentSample(torch::Tensor& image,torch::Tensor& mask,const AugmentationConfig & config,std::mt19937& rng) {
    if (!config.enabled) {
        return;
    }

    if (chance(config.original_probability, rng)) {
        return;
    }

    if (chance(config.horizontal_flip, rng)) {
        image = image.flip({2});
        mask = mask.flip({2});
    }

    if(chance(config.vertical_flip, rng)){
        image=image.flip({1});
        mask=mask.flip({1});
    }

    if(chance(config.rotation,rng)){
        auto rand=randomInt(1,3,rng);
        image=torch::rot90(image,rand,{1,2});
        mask=torch::rot90(mask,rand,{1,2});
    }

    if (chance(config.scale, rng)){
        if (chance(config.scale, rng)) {
            scaleSample(image, mask, randomDouble(0.6, 1.4, rng));
        }
    }

    if(chance(config.brightness, rng)){
        double brightness=randomDouble(-0.25,0.25,rng);
        image=(image+brightness).clamp(0,1);
    }

    if(chance(config.contrast, rng)){
        double contrast=randomDouble(0.75,1.25,rng);
        auto mean=image.mean();
        image=((image-mean)*contrast+mean).clamp(0,1);
    }

    if(chance(config.saturation, rng)){
        double saturation=randomDouble(0.75,1.25,rng);

        auto grey=0.299*image[0]+0.587*image[1]+ 0.114*image[2];
        grey=grey.unsqueeze(0);
        
        image=((image-grey)*saturation+grey).clamp(0,1);
    }

    if(chance(config.noise, rng)){
        auto sigma=randomDouble(0.01,0.05,rng);
        auto noise=torch::randn_like(image)*sigma;
        image=(image+noise).clamp(0,1);
    }

    if (chance(config.blur, rng)){
        image = F::avg_pool2d(image.unsqueeze(0),
            F::AvgPool2dFuncOptions(3).stride(1).padding(1).count_include_pad(false)
        ).squeeze(0).clamp(0, 1);
    }

}