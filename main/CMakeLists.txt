idf_component_register(
    SRCS "main.cpp" "net.cpp"
    INCLUDE_DIRS "."
    REQUIRES tinyasr_p4 m5unified fatfs sdmmc driver esp_timer esp_eth esp_netif esp_http_server esp_event
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3)
