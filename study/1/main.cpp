#include <iostream>
#include<vector>
#include "regtangl.h"
#include <stdexcept>

int main(){
    std::vector<Rectangle> recs={Rectangle(1,5,4),Rectangle(2,7,3),Rectangle(3,3,2),Rectangle(4,-2,3),Rectangle(5,0,5)};
    for (const Rectangle&i : recs){
        try{
            if (i.isValid()){
                std::cout<<"id: "<<i.getId()<<" width: "<<i.getWidth()<<" height: "<<i.getHeight()<<" sqware: "<<calculateArea(i)<<std::endl;
            }
        }
        catch(const std::invalid_argument & e){
            std::cerr<<e.what()<<std::endl;
        }
    }
    return 0;
}