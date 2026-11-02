#include "regtangl.h"
#include <stdexcept>

Rectangle::Rectangle(int i,int w,int h):id(i),width(w),height(h){
}
bool Rectangle::isValid()const{

    return width>0 &&height>0;
}
int Rectangle::getWidth()const{
    return width;
}
int Rectangle::getId()const{
    return id;
}
int Rectangle::getHeight()const{
    return height;
}

int calculateArea(const Rectangle& rectangle) {
    if (rectangle.isValid()){
        return rectangle.getHeight()*rectangle.getWidth(); 
    }
    else{
        throw std::invalid_argument("стороны меньше или равен 0");
    }
    
}



