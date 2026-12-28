# Tests for the GAN and the CNN, built on their own. Point CMake at libtorch:
#   cmake -S tests -B build-tests -DCMAKE_PREFIX_PATH=/path/to/libtorch
#   cmake --build build-tests && ctest --test-dir build-tests --output-on-failure
cmake_minimum_required(VERSION 3.15)
project(AIDojoTests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

find_package(Torch REQUIRED)
set(ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(test_gan test_gan.cpp)
target_include_directories(test_gan PRIVATE ${ROOT}/Advanced)
target_link_libraries(test_gan PRIVATE ${TORCH_LIBRARIES})
add_test(NAME test_gan COMMAND test_gan)

add_executable(test_cnn test_cnn.cpp ${ROOT}/Intermediate/cnn.cpp)
target_include_directories(test_cnn PRIVATE ${ROOT}/Intermediate)
target_link_libraries(test_cnn PRIVATE ${TORCH_LIBRARIES})
add_test(NAME test_cnn COMMAND test_cnn)

# Compiles the training code without running it, so a broken build fails here too.
add_library(gan_training_builds OBJECT ${ROOT}/Advanced/main.cpp)
target_include_directories(gan_training_builds PRIVATE ${ROOT}/Advanced ${ROOT}/Utility)
target_link_libraries(gan_training_builds PRIVATE ${TORCH_LIBRARIES})
