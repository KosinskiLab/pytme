// 3D complex-to-real inverse FFT as an XLA FFI custom call.
//
// Copyright (c) 2026 European Molecular Biology Laboratory
//
// Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>

#include <cuda_runtime_api.h>
#include <cufft.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

struct CachedPlan {
  CachedPlan(cufftHandle handle, size_t workspace_bytes)
      : handle(handle), workspace_bytes(workspace_bytes) {}

  cufftHandle handle;
  size_t workspace_bytes;
  std::mutex mu;
};

// Plan for a given shape belongs to the device.
static bool GetPlan(long long n0, long long n1, long long n2, long long batch,
                    CachedPlan **out) {
  static std::mutex mu;
  static std::map<std::tuple<int, long long, long long, long long, long long>,
                  CachedPlan> cache;
  std::lock_guard<std::mutex> lock(mu);

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return false;

  auto key = std::make_tuple(device, n0, n1, n2, batch);
  auto it = cache.find(key);
  if (it != cache.end()) {
    *out = &it->second;
    return true;
  }

  long long n[3] = {n0, n1, n2};
  long long inembed[3] = {n0, n1, n2 / 2 + 1};
  long long onembed[3] = {n0, n1, n2};
  long long idist = n0 * n1 * (n2 / 2 + 1);
  long long odist = n0 * n1 * n2;
  cufftHandle plan;
  if (cufftCreate(&plan) != CUFFT_SUCCESS) return false;

  // Query the completed plan's actual workspace requirement after planning.
  size_t workspace_bytes = 0;
  if (cufftSetAutoAllocation(plan, 0) != CUFFT_SUCCESS ||
      cufftMakePlanMany64(plan, 3, n, inembed, 1, idist, onembed, 1, odist,
                          CUFFT_C2R, batch, &workspace_bytes) != CUFFT_SUCCESS ||
      cufftGetSize(plan, &workspace_bytes) != CUFFT_SUCCESS) {
    cufftDestroy(plan);
    return false;
  }
  *out = &cache.try_emplace(key, plan, workspace_bytes).first->second;
  return true;
}

static ffi::Error ImplDonate(cudaStream_t stream, ffi::ScratchAllocator scratch,
                             ffi::AnyBuffer input,
                             ffi::Result<ffi::AnyBuffer> donated,
                             ffi::Result<ffi::AnyBuffer> output) {
  auto d = output->dimensions();
  const int rank = static_cast<int>(d.size());
  if (rank < 3) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "need rank >= 3");
  }
  long long n0 = d[rank - 3];
  long long n1 = d[rank - 2];
  long long n2 = d[rank - 1];
  long long batch = 1;
  for (int i = 0; i < rank - 3; ++i) batch *= d[i];

  void *src = donated->untyped_data();
  if (src != input.untyped_data()) {
    size_t bytes = static_cast<size_t>(batch) * n0 * n1 * (n2 / 2 + 1) * 8;
    cudaMemcpyAsync(src, input.untyped_data(), bytes, cudaMemcpyDeviceToDevice,
                    stream);
  }
  CachedPlan *plan;
  if (!GetPlan(n0, n1, n2, batch, &plan)) {
    return ffi::Error(ffi::ErrorCode::kInternal, "cuFFT plan creation failed");
  }

  void *area = nullptr;
  if (plan->workspace_bytes != 0) {
    auto allocation = scratch.Allocate(plan->workspace_bytes, alignof(cufftComplex));
    if (!allocation.has_value()) {
      return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                        "cuFFT scratch allocation failed");
    }
    area = *allocation;
  }

  // TODO: Check for stale bindings and work area loss after stream chagnes.
  std::lock_guard<std::mutex> lock(plan->mu);
  if (cufftSetStream(plan->handle, stream) != CUFFT_SUCCESS) {
    return ffi::Error(ffi::ErrorCode::kInternal, "cufftSetStream failed");
  }

  if (plan->workspace_bytes != 0 &&
      cufftSetWorkArea(plan->handle, area) != CUFFT_SUCCESS) {
    return ffi::Error(ffi::ErrorCode::kInternal, "cufftSetWorkArea failed");
  }

  auto status = cufftExecC2R(plan->handle, reinterpret_cast<cufftComplex *>(src),
                             reinterpret_cast<cufftReal *>(output->untyped_data()));
  if (status != CUFFT_SUCCESS) {
    return ffi::Error(ffi::ErrorCode::kInternal, "cufftExecC2R failed");
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(UnnormIrfft3dDonate, ImplDonate,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>());
