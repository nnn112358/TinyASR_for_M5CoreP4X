set(TINYASR_P4_SRCS
    "src/rans.cpp"
    "src/fbank.cpp"
    "src/kernels_ref.cpp"
    "src/model_loader.cpp"
    "src/zapformer.cpp"
)

if(IDF_TARGET STREQUAL "esp32p4")
    list(APPEND TINYASR_P4_SRCS "src/kernels_pie.S")
endif()

idf_component_register(
    SRCS ${TINYASR_P4_SRCS}
    INCLUDE_DIRS "include"
    PRIV_INCLUDE_DIRS "src"
    REQUIRES freertos esp_common
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3)
