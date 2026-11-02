#include <opencv2/core.hpp>
#include<opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>

int main(){
    cv::Mat image= cv::imread("photo.jpg",cv::IMREAD_COLOR);
    if (image.empty()){
        std::cerr<<"Cannot open image"<<std::endl;
        return 1;
    }
    int row=image.rows;
    int col=image.cols;
    int chanel=image.channels();
    cv::Vec3b pixel =image.at<cv::Vec3b>(0,0);
    int blue =pixel[0];
    int green =pixel[1];
    int red =pixel[2];
    try{
        bool saved =cv::imwrite("result.png",image);
        if (!saved){
            std::cerr<<"Cannot save image"<<std::endl;
            return 1;
        }
    }
    catch(const cv::Exception& e){
        std::cerr<<"OpenCV error: "<<e.what()<<std::endl;
        return 1;
    }

    cv::Mat mask(row,col,CV_8UC1,cv::Scalar(0));
    cv::rectangle(mask,cv::Rect(30,40,1200,800),cv::Scalar(255),cv::FILLED);
    cv::rectangle(mask,cv::Rect(0,0,20,30),cv::Scalar(255),cv::FILLED);
    try{
        bool saved =cv::imwrite("mask.png",mask);
        if (!saved){
            std::cerr<<"Cannot save mask"<<std::endl;
            return 1;
        }
    }
    catch(const cv::Exception& e){
        std::cerr<<"OpenCV error: "<<e.what()<<std::endl;
        return 1;
    }
    cv::Mat colored =image.clone();
    colored.setTo(cv::Scalar(0,0,255),mask);
    cv::Mat overlay;
    cv::addWeighted(image, 0.7, colored, 0.3, 0, overlay);
    try{
        bool result =cv::imwrite("result1.png",overlay);
        if(!result){
            std::cerr<<"Ошибка при создании результата"<<std::endl;
            return 1;
        }
    }
    catch(const cv::Exception& e){
        std::cerr<<"ошибка OpenCV"<<e.what()<<std::endl;
        return 1;
    }
    cv::Mat smal_mask_1;
    cv::resize(mask,smal_mask_1,cv::Size(256,256),0,0,cv::INTER_NEAREST);
    cv::Mat smal_mask_2;
    cv::resize(mask,smal_mask_2,cv::Size(256,256),0,0,cv::INTER_LINEAR);
    try{
        bool result_1 =cv::imwrite("smal_mask_1.png",smal_mask_1);
        if(!result_1){
            std::cerr<<"Ошибка при создании результата"<<std::endl;
            return 1;
        }
    }
    catch(const cv::Exception& e){
        std::cerr<<"ошибка OpenCV"<<e.what()<<std::endl;
        return 1;
    }
    try{
        bool result_2 =cv::imwrite("smal_mask_2.png",smal_mask_2);
        if(!result_2){
            std::cerr<<"Ошибка при создании результата"<<std::endl;
            return 1;
        }
    }
    catch(const cv::Exception& e){
        std::cerr<<"ошибка OpenCV"<<e.what()<<std::endl;
        return 1;
    }
    
    return 0;
}