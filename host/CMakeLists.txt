cmake_minimum_required(VERSION 3.16)
project(tinyasr_p4_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(tinyasr_p4_host
    main.cpp
    ../components/tinyasr_p4/src/rans.cpp
    ../components/tinyasr_p4/src/fbank.cpp
    ../components/tinyasr_p4/src/kernels_ref.cpp
    ../components/tinyasr_p4/src/model_loader.cpp
    ../components/tinyasr_p4/src/zapformer.cpp
)

target_include_directories(tinyasr_p4_host PRIVATE
    ../components/tinyasr_p4/include
    ../components/tinyasr_p4/src
)

target_compile_options(tinyasr_p4_host PRIVATE -O3 -Wall -Wextra)
