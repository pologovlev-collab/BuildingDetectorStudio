#include <gtest/gtest.h>
#include "regtangl.h"
#include <stdexcept>

TEST(RectangleTest, CorrectArea){
    Rectangle r(1,5,4);
    Rectangle r1(2,0,5);
    EXPECT_EQ(calculateArea(r), 20);
    EXPECT_THROW(calculateArea(r1),std::invalid_argument);
    EXPECT_EQ(r1.isValid(), false);
    EXPECT_EQ(r.isValid(), true);
}