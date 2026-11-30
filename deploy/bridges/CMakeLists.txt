cmake_minimum_required(VERSION 3.18)
project(php_booster_transport LANGUAGES CXX)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)
pybind11_add_module(booster_sdk_transport sdk.cpp)
target_compile_features(booster_sdk_transport PRIVATE cxx_std_17)
target_include_directories(booster_sdk_transport PRIVATE "${BOOSTER_SDK_ROOT}/include")
target_link_libraries(booster_sdk_transport PRIVATE
  "${BOOSTER_SDK_ROOT}/lib/${CMAKE_SYSTEM_PROCESSOR}/libbooster_robotics_sdk.a"
  Threads::Threads ${CMAKE_DL_LIBS} rt)
