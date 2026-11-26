cmake_minimum_required(VERSION 3.16)
project(hand3d_pnp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core calib3d)

add_executable(hand3d_pnp hand3d_pnp.cpp)
target_link_libraries(hand3d_pnp PRIVATE ${OpenCV_LIBS})
target_include_directories(hand3d_pnp PRIVATE ${OpenCV_INCLUDE_DIRS})
