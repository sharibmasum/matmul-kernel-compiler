#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                \
    do                                                                  \
    {                                                                   \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess)                                         \
        {                                                               \
            printf("CUDA ERROR %s at %s:%d\n", cudaGetErrorString(err), \
                   __FILE__, __LINE__);                                 \
            exit(1);                                                    \
        }                                                               \
    } while (0)

template <typename F>
float timeMS(F launch, int runs)
{
    if (runs <= 0)
    {
        runs = 1;
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm-up runs
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> samples;
    samples.reserve(static_cast<size_t>(runs));

    for (int i = 0; i < runs; i++)
    {
        cudaEventRecord(start);
        launch();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        samples.push_back(ms);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::sort(samples.begin(), samples.end());
    const size_t mid = samples.size() / 2;
    if (samples.size() % 2 == 1)
    {
        return samples[mid];
    }
    return 0.5f * (samples[mid - 1] + samples[mid]);
}

inline bool matches(const float *got, const float *ref, size_t count)
{
    for (size_t i = 0; i < count; i++)
    {
        if (fabsf(got[i] - ref[i]) > 1e-3f * fmaxf(1.0f, fabsf(ref[i])))
        {
            return false;
        }
    }
    return true;
}