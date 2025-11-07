cmake_minimum_required(VERSION 3.15)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# MinGW特定设置
set(CMAKE_CXX_COMPILER "g++")
set(CMAKE_C_COMPILER "gcc")

# utf8支持
add_compile_options("$<$<CXX_COMPILER_ID:GNU>:-fexec-charset=UTF-8>")
add_compile_options("$<$<CXX_COMPILER_ID:GNU>:-finput-charset=UTF-8>")

project(majiang_cpp)

# pybind11相关设置
set(PYTHON_EXECUTABLE "C:/Users/32154/AppData/Local/Programs/Python/Python311/python.exe")
set(Python_ROOT_DIR "C:/Users/32154/AppData/Local/Programs/Python/Python311")
set(PYBIND11_PYTHON_VERSION 3.11)
set(BUILD_SHARED_LIBS OFF)

# 设置 pybind11 的目录路径
set(pybind11_DIR "C:/Users/32154/AppData/Local/Programs/Python/Python311/Lib/site-packages/pybind11/share/cmake/pybind11")

# 寻找 Python 包
find_package(Python 3.11 EXACT REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 CONFIG REQUIRED)

# 添加 C++ 模块
pybind11_add_module(majiang_cpp majiang_cpp.cpp)

# 设置输出目录
set_target_properties(majiang_cpp PROPERTIES 
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    POSITION_INDEPENDENT_CODE ON
)

# MinGW 特定的编译和链接选项
target_compile_options(majiang_cpp PRIVATE 
    -Wall 
    -Wextra 
    -O3 
    -march=native
)

target_link_options(majiang_cpp PRIVATE 
    -static
    -static-libgcc 
    -static-libstdc++
)

# 调试信息
message(STATUS "Using C++ compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "Python version: ${Python_VERSION}")
message(STATUS "Python Libraries: ${Python_LIBRARIES}")
message(STATUS "Python Include Dirs: ${Python_INCLUDE_DIRS}")


