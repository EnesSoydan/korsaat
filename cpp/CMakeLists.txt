# Modeli Python olmadan çalıştıran program. Derlemesi README'de.
cmake_minimum_required(VERSION 3.24)
project(korsaat LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(MSVC)
  add_compile_options(/W4 /utf-8 /permissive-)
endif()

# Kutu hesabı hiçbir kitaplık istemez, her yerde denenebilir.
add_library(boxes STATIC src/boxes.cpp)
add_executable(test_boxes tests/test_boxes.cpp)
target_link_libraries(test_boxes PRIVATE boxes)
enable_testing()
add_test(NAME boxes COMMAND test_boxes)

# Programın kendisi TensorRT'yi ister. İki klasör de elle indirilir, depoya girmez.
set(TENSORRT_DIR "$ENV{TENSORRT_DIR}" CACHE PATH "TensorRT klasörü")
set(CUDA_DIR "$ENV{CUDA_DIR}" CACHE PATH "CUDA klasörü")
if(TENSORRT_DIR AND CUDA_DIR)
  find_library(TENSORRT nvinfer_11 PATHS "${TENSORRT_DIR}/lib" REQUIRED NO_DEFAULT_PATH)
  find_library(CUDART cudart PATHS "${CUDA_DIR}/lib/x64" REQUIRED NO_DEFAULT_PATH)
  add_executable(korsaat src/main.cpp src/engine.cpp src/image.cpp)
  target_include_directories(korsaat SYSTEM PRIVATE "${TENSORRT_DIR}/include" "${CUDA_DIR}/include")
  target_link_libraries(korsaat PRIVATE boxes "${TENSORRT}" "${CUDART}" windowscodecs ole32)
endif()
