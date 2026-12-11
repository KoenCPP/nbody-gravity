cmake_minimum_required(VERSION 3.16)
project(nbody CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# SFML 3 exports SFML::Graphics; SFML 2.5+ exports sfml-graphics.
find_package(SFML 3 QUIET COMPONENTS Graphics)
if(SFML_FOUND)
    set(SFML_LIBS SFML::Graphics)
else()
    find_package(SFML 2.5 REQUIRED COMPONENTS graphics window system)
    set(SFML_LIBS sfml-graphics sfml-window sfml-system)
endif()

add_executable(nbody main.cpp)
target_link_libraries(nbody PRIVATE ${SFML_LIBS})

if(NOT MSVC)
    target_compile_options(nbody PRIVATE -O2 -Wall -Wextra)
endif()
