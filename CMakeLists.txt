cmake_minimum_required(VERSION 3.20)
project(koneko-cpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)
# Fused operations are written out where they are wanted, so that every compiler rounds alike.
add_compile_options(-ffp-contract=off)

add_library(koneko STATIC
    src/audio/ops.cpp src/audio/spectrum.cpp
    src/audio/audio.cpp src/audio/product.cpp src/audio/flow.cpp src/audio/attention.cpp src/audio/vocoder.cpp
    src/cores.cpp src/generate.cpp src/gguf.cpp src/kv-cache.cpp src/linear.cpp src/model.cpp src/pages.cpp
    src/parallel.cpp src/sampling.cpp src/voice.cpp src/kernels/dispatch.cpp src/kernels/plain.cpp)
target_include_directories(koneko PUBLIC src)
target_link_libraries(koneko PUBLIC Threads::Threads)

# A kernel set's compile options apply to its own file alone; tests/isa-audit.py checks the result.
function(add_kernels name file)
    add_library(${name} OBJECT src/kernels/${file})
    target_include_directories(${name} PRIVATE src)
    target_compile_options(${name} PRIVATE ${ARGN})
    target_sources(koneko PRIVATE $<TARGET_OBJECTS:${name}>)
endfunction()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_kernels(audio512 ../audio/simd.cpp -mavx512f -mfma -ffp-contract=fast -DAUDIO_SET=wide_audio_kernels)
    add_kernels(audio256 ../audio/simd.cpp -mavx2 -mfma -ffp-contract=fast -DAUDIO_SET=avx2_audio_kernels)
    add_kernels(audio_bf16 ../audio/bf16.cpp -mavx512f -mavx512bw -mavx512bf16)
    add_kernels(avx512 avx512.cpp -mavx512f -mavx512bw -mavx512vnni -mf16c -mfma)
    add_kernels(avx2 avx2.cpp -mavx2 -mf16c -mfma)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    add_kernels(audio_arm ../audio/simd.cpp -march=armv8-a -ffp-contract=fast -DAUDIO_SET=arm_audio_kernels)
    add_kernels(dotprod arm.cpp -march=armv8.2-a+dotprod -DDOTPROD)
    add_kernels(neon arm.cpp -march=armv8-a)
endif()

function(add_tool name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE koneko)
endfunction()
add_tool(koneko-cpu tools/main.cpp)
add_tool(probe bench/probe.cpp)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_tool(peak bench/peak.cpp)
endif()

enable_testing()
add_tool(kernels-check tests/kernels.cpp)
add_tool(threads-check tests/threads.cpp)
add_test(NAME kernels COMMAND kernels-check)
add_test(NAME plain-kernels COMMAND ${CMAKE_COMMAND} -E env KONEKO_KERNELS=plain $<TARGET_FILE:kernels-check>)
add_test(NAME threads COMMAND threads-check)
add_tool(audio-check tests/audio.cpp)
add_tool(audio-kernels-check tests/audio_kernels.cpp)
add_test(NAME audio-products COMMAND audio-kernels-check)
add_test(NAME audio-plain COMMAND ${CMAKE_COMMAND} -E env KONEKO_KERNELS=plain $<TARGET_FILE:audio-kernels-check>)
add_tool(voice-encoder "tools/clone.cpp;src/clone/networks.cpp;src/clone/frontend.cpp")

find_package(Python3 3.9 COMPONENTS Interpreter REQUIRED)
add_test(NAME frontend COMMAND ${Python3_EXECUTABLE} -S ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend.py)
