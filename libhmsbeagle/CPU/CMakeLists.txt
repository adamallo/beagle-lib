add_library(hmsbeagle-cpu SHARED
        BeagleCPU4StateImpl.h
        BeagleCPU4StateImpl.hpp
        BeagleCPUImpl.h
        BeagleCPUImpl.hpp
        BeagleCPUPlugin.cpp
        BeagleCPUPlugin.h
        EigenDecomposition.h
        EigenDecompositionCube.h
        EigenDecompositionCube.hpp
        EigenDecompositionSquare.h
        EigenDecompositionSquare.hpp
        Precision.h
        SSEDefinitions.h
        )

install(TARGETS hmsbeagle-cpu
    DESTINATION ${BEAGLE_INSTALL_DIR}
    COMPONENT cpu
    )

SET_TARGET_PROPERTIES(hmsbeagle-cpu
    PROPERTIES
    SOVERSION "${BEAGLE_PLUGIN_VERSION_EXTENDED}"
	SUFFIX "${BEAGLE_PLUGIN_SUFFIX}"
    )

if(NOT MSVC)
	target_compile_options(hmsbeagle-cpu PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
endif(NOT MSVC)

if(BUILD_SSE)
add_library(hmsbeagle-cpu-sse SHARED
        BeagleCPU4StateSSEImpl.h
        BeagleCPU4StateSSEImpl.hpp
        BeagleCPU4StateImpl.h
        BeagleCPU4StateImpl.hpp
        BeagleCPUSSEImpl.h
        BeagleCPUSSEImpl.hpp
        BeagleCPUImpl.h
        BeagleCPUImpl.hpp
        BeagleCPUSSEPlugin.cpp
        BeagleCPUSSEPlugin.h
        EigenDecomposition.h
        EigenDecompositionCube.h
        EigenDecompositionCube.hpp
        EigenDecompositionSquare.h
        EigenDecompositionSquare.hpp
        Precision.h
        SSEDefinitions.h
        SSEKernels.h
        BeagleCPUAdjointSSE.h
        BeagleCPUAdjointSSE.hpp
        BeagleCPUAdjoint4StateSSE.h
        BeagleCPUAdjoint4StateSSE.hpp
        )

# Keep the dispatcher and the existing branch products at the build's baseline
# ISA. Only the individual AVX kernels need wider instructions. Native tuning must
# remain off for binaries intended to run on a different CPU.
option(BUILD_PHYFUM_DAUGHTER_AVX "Include AVX and experimental AVX-512 daughter sums on x86-64" ON)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND
   CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
    target_sources(hmsbeagle-cpu-sse PRIVATE DaughterSSE2.cpp)
    target_compile_definitions(hmsbeagle-cpu-sse PRIVATE PHYFUM_DAUGHTER_SSE2)
    set_source_files_properties(DaughterSSE2.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    if(BUILD_PHYFUM_DAUGHTER_AVX)
        target_sources(hmsbeagle-cpu-sse PRIVATE DaughterAVX.cpp)
        target_compile_definitions(hmsbeagle-cpu-sse PRIVATE PHYFUM_DAUGHTER_AVX)
        set_source_files_properties(DaughterAVX.cpp PROPERTIES COMPILE_OPTIONS "-mavx;-ffp-contract=off")
        # GCC's generic x86 target can split each unaligned AVX access in two.
        # Keep the packed daughter rows in full 256-bit loads and stores.
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            set_property(SOURCE DaughterAVX.cpp APPEND PROPERTY COMPILE_OPTIONS
                -mno-avx256-split-unaligned-load -mno-avx256-split-unaligned-store)
        endif()

        # Build where the compiler supports AVX-512F, even on a baseline host.
        # The eight-pattern kernel always requires a separate runtime request.
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("-mavx512f" PHYFUM_COMPILER_HAS_AVX512F)
        if(PHYFUM_COMPILER_HAS_AVX512F)
            target_sources(hmsbeagle-cpu-sse PRIVATE DaughterAVX512.cpp)
            target_compile_definitions(hmsbeagle-cpu-sse PRIVATE PHYFUM_DAUGHTER_AVX512)
            set_source_files_properties(DaughterAVX512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-ffp-contract=off")
        endif()
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$" AND
       CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
    target_sources(hmsbeagle-cpu-sse PRIVATE DaughterNEON.cpp)
    target_compile_definitions(hmsbeagle-cpu-sse PRIVATE PHYFUM_DAUGHTER_NEON)
endif()

install(TARGETS hmsbeagle-cpu-sse
	DESTINATION ${BEAGLE_INSTALL_DIR}
	COMPONENT cpu_sse
    )

SET_TARGET_PROPERTIES(hmsbeagle-cpu-sse
    PROPERTIES
    SOVERSION "${BEAGLE_PLUGIN_VERSION_EXTENDED}"
	SUFFIX "${BEAGLE_PLUGIN_SUFFIX}"
    )

if(NOT MSVC)
	target_compile_options(hmsbeagle-cpu-sse PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
endif(NOT MSVC)
endif(BUILD_SSE)

if(BUILD_SPECTRAL)
add_library(hmsbeagle-cpu-spectral SHARED
        BeagleCPUSpectralImpl.h
        BeagleCPUSpectralImpl.hpp
        BeagleCPUSpectralPlugin.cpp
        BeagleCPUSpectralPlugin.h
        BeagleCPUSpectralSSEImpl.h
        BeagleCPUSpectralSSEImpl.hpp
        BeagleCPU4StateSpectralSSEImpl.h
        BeagleCPU4StateSpectralSSEImpl.hpp
        SSEDefinitions.h
        SSEKernels.h
        BeagleCPUAdjointSSE.h
        BeagleCPUAdjointSSE.hpp
        BeagleCPUAdjoint4StateSSE.h
        BeagleCPUAdjoint4StateSSE.hpp
        EigenDecomposition.h
        EigenDecompositionSpectral.h
        EigenDecompositionSpectral.hpp
        AdjointMethods.h
        AdjointMethods.hpp
        Precision.h
        )
        
# target_compile_options(hmsbeagle-cpu-spectral PRIVATE
#     -fno-math-errno      # safe: no errno for math funcs
#     -fno-trapping-math   # safe: assumes FP exceptions don't trap
#     )        
#     
# target_compile_options(hmsbeagle-cpu-spectral PRIVATE
#     -Rpass=loop-vectorize          # shows vectorized loops
#     -Rpass-missed=loop-vectorize   # shows WHY a loop was skipped
#     -Rpass-analysis=loop-vectorize # detailed analysis
# 	)    

install(TARGETS hmsbeagle-cpu-spectral
	DESTINATION ${BEAGLE_INSTALL_DIR}
	COMPONENT cpu_spectral
    )

SET_TARGET_PROPERTIES(hmsbeagle-cpu-spectral
    PROPERTIES
    SOVERSION "${BEAGLE_PLUGIN_VERSION_EXTENDED}"
	SUFFIX "${BEAGLE_PLUGIN_SUFFIX}"
    )

if(NOT MSVC)
	target_compile_options(hmsbeagle-cpu-spectral PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
endif(NOT MSVC)
endif(BUILD_SPECTRAL)

if(BUILD_OPENMP)
	add_subdirectory("CMake_OpenMP")
endif(BUILD_OPENMP)
