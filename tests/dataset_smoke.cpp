#include "BuildingDataset.h"
#include <iostream>


int main(int argc,char* argv[]){
    constexpr int tileSize = bds::kTileSize;

    if (argc==3){
            std::cout<<"Image and mask loaded successfully."<<std::endl;
    } else {
            std::cerr << "Usage: " << argv[0] << " <image_path> <mask_path>" << std::endl;
            return 1;
    }
    try {
        auto image=loadImage(argv[1]);
        auto mask=loadMask(argv[2]);

        if (image.sizes()==torch::IntArrayRef({3,tileSize,tileSize})){
            std::cout<<"Image size is correct."<<std::endl;
        } else {
            std::cerr << "Error: Image size is not as expected." << std::endl;
            return 1;
        }
        if (mask.sizes()==torch::IntArrayRef({1,tileSize,tileSize})){
            std::cout<<"Mask size is correct."<<std::endl;
        } else {
            std::cerr << "Error: Mask size is not as expected." << std::endl;
            return 1;
        }
        if (image.max().item<float>()<=1.0 && image.min().item<float>()>=0){
            std::cout<<"Image values are in the correct range."<<std::endl;
        } else {
            std::cerr << "Error: Image values are not in the range [0, 1]." << std::endl;
            return 1;
        }
        if (image.dtype()==torch::kFloat32 && mask.dtype()==torch::kFloat32){
            std::cout<<"Data types are correct."<<std::endl;
        } else {
            std::cerr << "Error: Data types are not as expected." << std::endl;
            return 1;
        }
        if (image.size(1)==mask.size(1) && image.size(2)==mask.size(2)&&(mask.eq(0) | mask.eq(1)).all().item<bool>()){
            std::cout<<"Image and mask have the same number of dimensions."<<std::endl;
        } else {
            std::cerr << "Error: Image and mask do not have the same number of dimensions." << std::endl;
            return 1;
        }
        std::cout<<mask.mean().item<float>()*100.0f<<"% of the mask is occupied."<<std::endl;
        std::cout<<"All checks passed."<<std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}