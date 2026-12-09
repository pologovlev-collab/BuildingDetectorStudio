#include "Augmentation.h"

namespace F= torch::nn::functional;
namespace {

    bool chance(
        double probability,
        std::mt19937& rng
    ){
        std::bernoulli_distribution dist(probability);
        return dist(rng);
    };

    double randomDouble(
        double min,
        double max,
        std::mt19937& rng
    ){
        std::uniform_real_distribution<double> dist(min, max);
        return dist(rng);
    };

    int randomInt(
        int min,
        int max,
        std::mt19937& rng
    ){
        std::uniform_int_distribution<int> dist(min, max);
        return dist(rng);
    };
}



void augmentSample(
    torch::Tensor& image,
    torch::Tensor& mask,
    const AugmentationConfig & config,
    std::mt19937& rng
) {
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
        auto rand=randomInt(0,4,rng);
        image=torch::rot90(image,rand,{1,2});
        mask=torch::rot90(mask,rand,{1,2});
    }

    if(chance(config.scale,rng)){
        double randomS=randomDouble(0.6,1.4,rng);
        mask=F::interpolate(
            mask.unsqueeze(0),
            F::InterpolateFuncOptions()
            .size(std::vector<int64_t>{
                static_cast<int64_t>(mask.size(1)*randomS),
                static_cast<int64_t>(mask.size(2)*randomS)
            })
            .mode(torch::kBilinear)
        ).squeeze(0);

        image=F::interpolate(
            image.unsqueeze(0),
            F::InterpolateFuncOptions()
            .size(std::vector<int64_t>{
                static_cast<int64_t>(image.size(1)*randomS),
                static_cast<int64_t>(image.size(2)*randomS)
            })
            .mode(torch::kBilinear)
            .align_corners(false)
        ).squeeze(0);     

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

        auto grey=
            0.299*image[0]+
            0.587*image[1]+
            0.114*image[2];
        grey=grey.unsqueeze(0);
        
        image=((image-grey)*saturation+grey).clamp(0,1);
    }

    if(chance(config.noise, rng)){
        auto sigma=randomDouble(0.01,0.05,rng);
        auto noise=torch::randn_like(image)*sigma;
        image=(image+noise).clamp(0,1);
    }

}