cmake_minimum_required(VERSION 3.16)
project(moe_expert_viz LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE ON CACHE BOOL "" FORCE)

add_subdirectory(vendor/llama.cpp EXCLUDE_FROM_ALL)

add_executable(moe-trace cpp/moe_trace.cpp)
target_include_directories(moe-trace PRIVATE
    vendor/llama.cpp/include
    vendor/llama.cpp/ggml/include
    vendor/llama.cpp/vendor
)
target_link_libraries(moe-trace PRIVATE llama ggml)

