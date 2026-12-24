# Modeli Python olmadan çalıştıran program. Derlemesi README'de.
cmake_minimum_required(VERSION 3.24)
project(korsaat LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(MSVC)
  add_compile_options(/W4 /utf-8 /permissive-)
endif()

# Kareyi büyütmek ve kutuları seçmek hiçbir kitaplık istemez, her yerde denenebilir.
add_library(steps STATIC src/prepare.cpp src/boxes.cpp)
target_include_directories(steps PUBLIC src)
add_executable(test_steps tests/test_steps.cpp)
target_link_libraries(test_steps PRIVATE steps)
enable_testing()
add_test(NAME steps COMMAND test_steps)

# Programın kendisi TensorRT'yi ister. İki klasör de elle indirilir, depoya girmez.
set(TENSORRT_DIR "$ENV{TENSORRT_DIR}" CACHE PATH "TensorRT klasörü")
set(CUDA_DIR "$ENV{CUDA_DIR}" CACHE PATH "CUDA klasörü")
if(TENSORRT_DIR AND CUDA_DIR)
  find_library(TENSORRT nvinfer_11 PATHS "${TENSORRT_DIR}/lib" REQUIRED NO_DEFAULT_PATH)
  find_library(CUDART cudart PATHS "${CUDA_DIR}/lib/x64" REQUIRED NO_DEFAULT_PATH)
  add_executable(korsaat src/main.cpp src/engine.cpp src/reader.cpp)
  target_include_directories(korsaat SYSTEM PRIVATE "${TENSORRT_DIR}/include" "${CUDA_DIR}/include")
  target_link_libraries(korsaat PRIVATE steps "${TENSORRT}" "${CUDART}" windowscodecs ole32)
endif()
