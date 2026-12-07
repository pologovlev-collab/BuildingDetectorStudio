#include"BuildingExporter.h"

#include<opencv2/core/persistence.hpp>
#include<stdexcept>

void exportBuildingsJson(
    const std::vector<BuildingCandidate>& buildings,
    const cv::Size& imageSize,
    const std::string& path
){
    if(imageSize.width<=0||imageSize.height<=0){
        throw std::invalid_argument("Image size must be positive");
    }

    cv::FileStorage file(
        path,
        cv::FileStorage::WRITE|
        cv::FileStorage::FORMAT_JSON
    );
    

    if (!file.isOpened()){
        throw std::runtime_error("Could not open Json file");
    }

    file.write("image_width", imageSize.width);
    file.write("image_height", imageSize.height);
  
    file.write("building_count", static_cast<int>(buildings.size()));


    file.startWriteStruct("buildings", cv::FileNode::SEQ);

    for (const auto& building : buildings) {

        file.startWriteStruct("bulding",cv::FileNode::MAP);

        file.write("id", building.id);
        file.write("area", building.area);
        file.write("perimeter", building.perimeter);
        file.write("aspect_ratio", building.aspectRatio);
        file.write("extent", building.extent);
        file.write("compactness", building.compactness);
        file.write("solidity", building.solidity);

        
        file.startWriteStruct("bounding_box", cv::FileNode::MAP);
        file.write("x", building.boundingBox.x);
        file.write("y", building.boundingBox.y);
        file.write("width", building.boundingBox.width);
        file.write("height", building.boundingBox.height);
        file.endWriteStruct();

        file.startWriteStruct("center", cv::FileNode::MAP);
        file.write("x", building.center.x);
        file.write("y", building.center.y);
        file.endWriteStruct();

        //Записываем массив polygon
        file.startWriteStruct("polygon", cv::FileNode::SEQ);
        for (const auto& point : building.polygon) {
            file.startWriteStruct("point", cv::FileNode::MAP);
            file.write("x", point.x);
            file.write("y", point.y);
            file.endWriteStruct();
        }
        file.endWriteStruct();

   
        file.endWriteStruct();
    }


    file.endWriteStruct();

    file.release();
}