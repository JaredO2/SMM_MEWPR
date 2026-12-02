cmake_minimum_required(VERSION 3.21...4.4)
project(SMM_MEWPR VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(polyphony STATIC
    src/Wav.cpp
    src/Fft.cpp
    src/PolyphonicAnalyzer.cpp
    src/BasicPitch.cpp
    src/BasicPitchOrt.cpp
    src/SitarConditioning.cpp
    src/PerceptualTimbre.cpp
)
target_include_directories(polyphony PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
find_package(Threads REQUIRED)
target_link_libraries(polyphony PRIVATE Threads::Threads)
if(MSVC)
    target_compile_options(polyphony PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(polyphony PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(polyphonic_demo src/main.cpp)
target_link_libraries(polyphonic_demo PRIVATE polyphony)


add_executable(polyphonic_timbre src/PerceptualTimbreMain.cpp)
target_link_libraries(polyphonic_timbre PRIVATE polyphony)

add_executable(polyphonic_benchmark benchmarks/ReconstructionBenchmark.cpp)
target_link_libraries(polyphonic_benchmark PRIVATE polyphony)

include(CTest)
if(BUILD_TESTING)
    add_executable(performance_bridge_tests tests/PerformanceBridgeTests.cpp)
    target_include_directories(performance_bridge_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(MSVC)
        target_compile_options(performance_bridge_tests PRIVATE /UNDEBUG /W4)
    else()
        target_compile_options(performance_bridge_tests PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME performance_bridge_contract COMMAND performance_bridge_tests "${CMAKE_CURRENT_BINARY_DIR}/performance-fixtures")
    add_executable(native_note_events_tests tests/NativeNoteEventsTests.cpp)
    target_include_directories(native_note_events_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME native_note_schedule_and_excitation COMMAND native_note_events_tests)
    add_executable(polyphonic_tests tests/PolyphonicTests.cpp)
    target_link_libraries(polyphonic_tests PRIVATE polyphony)
    add_test(NAME polyphonic_recognition_and_reconstruction COMMAND polyphonic_tests)
    add_executable(basicpitch_tests tests/BasicPitchTests.cpp)
    target_link_libraries(basicpitch_tests PRIVATE polyphony)
    add_test(NAME basicpitch_decoder_without_model COMMAND basicpitch_tests)
    add_executable(sitar_conditioning_tests tests/SitarConditioningTests.cpp)
    target_link_libraries(sitar_conditioning_tests PRIVATE polyphony)
    add_test(NAME sitar_training_range_conditioning COMMAND sitar_conditioning_tests)
    add_executable(sitar_perceptual_tests tests/PerceptualTimbreTests.cpp)
    target_link_libraries(sitar_perceptual_tests PRIVATE polyphony)
    add_test(NAME sitar_perceptual_timbre COMMAND sitar_perceptual_tests)
    add_executable(sitar_dynamics_tests tests/SitarDynamicsTests.cpp)
    target_include_directories(sitar_dynamics_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME sitar_dynamic_stabilization COMMAND sitar_dynamics_tests)
    add_executable(sitar_note_events_tests tests/SitarNoteEventsTests.cpp)
    target_include_directories(sitar_note_events_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME sitar_note_events_and_event_level_gain COMMAND sitar_note_events_tests)
    add_executable(sitar_noise_ola_tests tests/ContinuousNoiseOLATests.cpp
                                    src/ContinuousNoiseOLA.cpp)
    target_include_directories(sitar_noise_ola_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME sitar_continuous_noise_ola COMMAND sitar_noise_ola_tests)
endif()

option(POLYPHONY_ENABLE_ONNX "Enable Basic Pitch ONNX Runtime inference" OFF)
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime release directory (contains include/ and lib/)")
if(POLYPHONY_ENABLE_ONNX)
    if(NOT ONNXRUNTIME_ROOT)
        message(FATAL_ERROR "Set ONNXRUNTIME_ROOT to an ONNX Runtime distribution directory")
    endif()
    find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS "${ONNXRUNTIME_ROOT}/include" REQUIRED NO_DEFAULT_PATH)
    find_library(ORT_LIBRARY NAMES onnxruntime
        HINTS "${ONNXRUNTIME_ROOT}/lib" REQUIRED NO_DEFAULT_PATH)
    target_include_directories(polyphony PRIVATE "${ORT_INCLUDE_DIR}")
    target_compile_definitions(polyphony PRIVATE POLYPHONY_WITH_ONNX=1)
    target_link_libraries(polyphony PRIVATE "${ORT_LIBRARY}")
    if(WIN32)
        find_file(ORT_RUNTIME_DLL NAMES onnxruntime.dll
            HINTS "${ONNXRUNTIME_ROOT}/lib" "${ONNXRUNTIME_ROOT}/bin" REQUIRED NO_DEFAULT_PATH)
        add_custom_command(TARGET polyphonic_demo POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ORT_RUNTIME_DLL}" "$<TARGET_FILE_DIR:polyphonic_demo>"
            VERBATIM)
    endif()
endif()
