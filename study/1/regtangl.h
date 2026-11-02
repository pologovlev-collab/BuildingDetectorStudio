#pragma once

class Rectangle{
    int id;
    int width;
    int height;
    public:
        Rectangle(int i,int w,int h);
        bool isValid()const;
        int getWidth()const;
        int getId()const;
        int getHeight()const;
};
int calculateArea(const Rectangle& rectangle);