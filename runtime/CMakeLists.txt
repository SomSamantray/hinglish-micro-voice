cmake_minimum_required(VERSION 3.16)
project(hmv_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(hmv_runtime SHARED
    src/hmv_engine.cpp
    src/hmv_c_api.cpp
)

target_include_directories(hmv_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(hmv_runtime PRIVATE
    -O3
    -Wall
    -Wextra
    -fvisibility=hidden
)

if(APPLE)
    set_target_properties(hmv_runtime PROPERTIES
        LINK_FLAGS "-Wl,-x"
    )
elseif(UNIX)
    set_target_properties(hmv_runtime PROPERTIES
        LINK_FLAGS "-Wl,-s"
    )
endif()
