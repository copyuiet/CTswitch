cmake_minimum_required(VERSION 3.12)
project(spare_windows LANGUAGES CXX)
if(NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Use Windows MSVC x64.")
endif()
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(SRC "${ROOT}/third_party/spare/src")
set(OM "${ROOT}/third_party/OpenMesh")
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(OpenMesh CONFIG REQUIRED PATHS "${OM}/share/OpenMesh/cmake" NO_DEFAULT_PATH)

# VS 2017 OpenMP requires signed loop indices. Only adjust loops immediately
# following an OpenMP directive in build copies. Leave upstream sources intact.
set(sources "${SRC}/main.cpp" "${SRC}/Registration.cpp" "${SRC}/tools/tools.cpp")
foreach(unit NonRigidreg.cpp tools/nodeSampler.cpp)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SRC}/${unit}")
  file(READ "${SRC}/${unit}" code)
  string(REGEX REPLACE "(#pragma omp parallel for[ \t\n]+for *[(])size_t i " "\\1long long i " code "${code}")
  set(out "${CMAKE_CURRENT_BINARY_DIR}/compat/${unit}")
  file(WRITE "${out}" "${code}")
  list(APPEND sources "${out}")
endforeach()
add_executable(spare ${sources})
set_target_properties(spare PROPERTIES CXX_STANDARD 14 CXX_STANDARD_REQUIRED YES
  RUNTIME_OUTPUT_DIRECTORY_RELEASE "${ROOT}/bin/spare")
target_include_directories(spare PRIVATE "${SRC}" "${SRC}/tools" "${SRC}/../include"
  "${ROOT}/third_party/eigen-3.4.0" "${OM}/include")
target_compile_definitions(spare PRIVATE USE_MSVC NOMINMAX _USE_MATH_DEFINES OPENMESHDLL)
target_compile_options(spare PRIVATE /bigobj /utf-8 /MP2)
target_link_libraries(spare PRIVATE OpenMP::OpenMP_CXX OpenMeshCore OpenMeshTools)
foreach(lib OpenMeshCore OpenMeshTools)
  add_custom_command(TARGET spare POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:${lib}>" "$<TARGET_FILE_DIR:spare>" VERBATIM)
endforeach()
