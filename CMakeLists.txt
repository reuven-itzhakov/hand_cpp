cmake_minimum_required(VERSION 3.16)
project(HandDetectionCpp CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

add_executable(hand_detection
    main.cpp
    HandTracker.cpp
    Max7219.cpp
    SignalHandler.cpp
    PipelineVisualizer.cpp
)

target_compile_options(hand_detection PRIVATE -O3 -Wall -Wextra)

target_include_directories(hand_detection PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(hand_detection PRIVATE
    ${OpenCV_LIBS}
    tensorflow-lite
    Threads::Threads
    dl
    atomic
)