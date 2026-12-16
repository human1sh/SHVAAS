cmake_minimum_required(VERSION 3.16)
project(shvaas_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate ONNX Runtime headers & shared library (from Python site-packages or user override)
set(ORT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include" CACHE PATH "ONNX Runtime include dir")

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND AND NOT ORT_LIB_PATH)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import onnxruntime, pathlib; p = pathlib.Path(onnxruntime.__file__).parent / 'capi'; libs = sorted(p.glob('libonnxruntime.so*')); print(libs[0] if libs else '')"
        OUTPUT_VARIABLE _PY_ORT_LIB
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_PY_ORT_LIB)
        set(ORT_LIB_PATH "${_PY_ORT_LIB}" CACHE FILEPATH "Path to libonnxruntime.so")
    endif()
endif()

add_executable(shvaas_infer src/shvaas_engine.cpp)
target_compile_options(shvaas_infer PRIVATE -O3 -Wall -Wextra)

if(EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h" AND EXISTS "${ORT_LIB_PATH}")
    message(STATUS "Building shvaas_infer WITH ONNX Runtime: ${ORT_LIB_PATH}")
    target_compile_definitions(shvaas_infer PRIVATE SHVAAS_USE_ORT=1)
    target_include_directories(shvaas_infer PRIVATE "${ORT_INCLUDE_DIR}")
    get_filename_component(_ORT_LIB_DIR "${ORT_LIB_PATH}" DIRECTORY)
    target_link_libraries(shvaas_infer PRIVATE "${ORT_LIB_PATH}")
    set_target_properties(shvaas_infer PROPERTIES
        BUILD_RPATH "${_ORT_LIB_DIR}"
        INSTALL_RPATH "${_ORT_LIB_DIR}"
    )
else()
    message(WARNING "ONNX Runtime headers/lib not found; building shvaas_infer without ORT inference")
endif()

enable_testing()
add_test(NAME shvaas_cpp_self_test COMMAND shvaas_infer --self-test)
