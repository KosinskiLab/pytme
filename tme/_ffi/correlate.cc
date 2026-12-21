// Host side of the fused correlation kernel.
//
// Copyright (c) 2026 European Molecular Biology Laboratory
//
// Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>

#include <cuda_runtime_api.h>
#include <cufft.h>
#include <nvrtc.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// Compile ``source`` for a first axis of ``length`` on ``arch`` into a cubin at ``output``.
extern "C" int CompileCorrelate(const char *source, int length, int arch, const char **includes,
                                int count, const char *output, char *log, size_t size) {
  std::ifstream file(source);
  std::stringstream text;
  text << file.rdbuf();
  const std::string code = text.str();

  std::vector<std::string> options = {
      "--std=c++17", "-default-device", "--gpu-architecture=sm_" + std::to_string(arch),
      "-DLENGTH=" + std::to_string(length), "-DARCH=" + std::to_string(arch) + "0"};
  for (int i = 0; i < count; ++i) options.push_back(std::string("-I") + includes[i]);
  std::vector<const char *> argv;
  for (const auto &option : options) argv.push_back(option.c_str());

  nvrtcProgram program;
  if (nvrtcCreateProgram(&program, code.c_str(), "correlate.cu", 0, nullptr, nullptr) !=
      NVRTC_SUCCESS) {
    std::snprintf(log, size, "nvrtcCreateProgram failed");
    return 1;
  }
  const nvrtcResult compiled =
      nvrtcCompileProgram(program, static_cast<int>(argv.size()), argv.data());

  size_t length_log = 0;
  nvrtcGetProgramLogSize(program, &length_log);
  std::string message(length_log, '\0');
  nvrtcGetProgramLog(program, message.data());
  std::snprintf(log, size, "%s", message.c_str());
  if (compiled != NVRTC_SUCCESS) {
    nvrtcDestroyProgram(&program);
    return 1;
  }

  size_t bytes = 0;
  nvrtcGetCUBINSize(program, &bytes);
  std::vector<char> cubin(bytes);
  nvrtcGetCUBIN(program, cubin.data());
  nvrtcDestroyProgram(&program);
  std::ofstream out(output, std::ios::binary);
  out.write(cubin.data(), static_cast<std::streamsize>(bytes));
  return out.good() ? 0 : 1;
}

namespace {

struct Module {
  cudaLibrary_t library = nullptr;
  cudaKernel_t kernel = nullptr;
  // Supported, block shape, dynamic shared memory and columns per block.
  unsigned config[6] = {};
};

// Modules by device and cubin path, loaded once per process.
Module *GetModule(const std::string &path) {
  static std::mutex mu;
  static std::map<std::tuple<int, std::string>, Module> cache;
  std::lock_guard<std::mutex> lock(mu);

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return nullptr;
  auto key = std::make_tuple(device, path);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;

  Module module;
  void *config = nullptr;
  size_t bytes = 0;
  if (cudaLibraryLoadFromFile(&module.library, path.c_str(), nullptr, nullptr, 0, nullptr,
                              nullptr, 0) != cudaSuccess ||
      cudaLibraryGetKernel(&module.kernel, module.library, "correlate") != cudaSuccess ||
      cudaLibraryGetGlobal(&config, &bytes, module.library, "correlate_config") != cudaSuccess ||
      bytes != sizeof(module.config) ||
      cudaMemcpy(module.config, config, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFuncSetAttribute(reinterpret_cast<const void *>(module.kernel),
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(module.config[4])) != cudaSuccess) {
    return nullptr;
  }
  return &cache.try_emplace(key, module).first->second;
}

}  // namespace

// Whether the cubin at ``path`` has a kernel for its length, -1 if it does not load.
extern "C" int CorrelateSupported(const char *path) {
  Module *module = GetModule(path);
  return module == nullptr ? -1 : static_cast<int>(module->config[0]);
}

namespace {

struct CachedPlan {
  CachedPlan(cufftHandle handle, size_t workspace_bytes)
      : handle(handle), workspace_bytes(workspace_bytes) {}

  cufftHandle handle;
  size_t workspace_bytes;
  std::mutex mu;
};

// 2D inverse over the n0 slabs of the remaining two axes. Plans belong to the device.
bool GetPlan(long long n0, long long n1, long long n2, CachedPlan **out) {
  static std::mutex mu;
  static std::map<std::tuple<int, long long, long long, long long>, CachedPlan> cache;
  std::lock_guard<std::mutex> lock(mu);

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return false;
  auto key = std::make_tuple(device, n0, n1, n2);
  auto it = cache.find(key);
  if (it != cache.end()) {
    *out = &it->second;
    return true;
  }

  long long n[2] = {n1, n2};
  long long inembed[2] = {n1, n2 / 2 + 1};
  long long onembed[2] = {n1, n2};
  cufftHandle plan;
  if (cufftCreate(&plan) != CUFFT_SUCCESS) return false;

  size_t workspace_bytes = 0;
  if (cufftSetAutoAllocation(plan, 0) != CUFFT_SUCCESS ||
      cufftMakePlanMany64(plan, 2, n, inembed, 1, n1 * (n2 / 2 + 1), onembed, 1, n1 * n2,
                          CUFFT_C2R, n0, &workspace_bytes) != CUFFT_SUCCESS ||
      cufftGetSize(plan, &workspace_bytes) != CUFFT_SUCCESS) {
    cufftDestroy(plan);
    return false;
  }

  *out = &cache.try_emplace(key, plan, workspace_bytes).first->second;
  return true;
}

// partial (..., n1, n2 / 2 + 1, rows), spectrum (..., n1, n2 / 2 + 1, n0), out (..., n0, n1, n2),
// work (..., n0, n1, n2 / 2 + 1). Leading axes of size one broadcast.
ffi::Error Impl(cudaStream_t stream, ffi::ScratchAllocator scratch,
                ffi::Buffer<ffi::C64> partial, ffi::Buffer<ffi::C64> spectrum,
                ffi::Result<ffi::Buffer<ffi::F32>> out, ffi::Result<ffi::Buffer<ffi::C64>> work,
                std::string_view kernel) {
  Module *module = GetModule(std::string(kernel));
  if (module == nullptr || module->config[0] == 0) {
    return ffi::Error(ffi::ErrorCode::kFailedPrecondition, "correlation kernel unavailable");
  }

  auto pd = partial.dimensions();
  auto sd = spectrum.dimensions();
  auto od = out->dimensions();
  const int lead = static_cast<int>(od.size()) - 3;
  if (pd.size() != od.size() || sd.size() != od.size()) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "inputs need the output's rank");
  }

  long long batch = 1;
  for (int i = 0; i < lead; ++i) {
    if ((pd[i] != 1 && pd[i] != od[i]) || (sd[i] != 1 && sd[i] != od[i])) {
      return ffi::Error(ffi::ErrorCode::kInvalidArgument, "leading axes do not broadcast");
    }
    batch *= od[i];
  }

  const long long n0 = od[lead], n1 = od[lead + 1], n2 = od[lead + 2];
  unsigned long long columns = static_cast<unsigned long long>(n1) * (n2 / 2 + 1);
  const unsigned long long stride = static_cast<unsigned long long>(n0) * columns;
  unsigned rows = static_cast<unsigned>(pd[lead + 2]);

  // Trailing axes with a whole partial and one spectrum run in a single launch.
  int inner = lead;
  unsigned count = 1;
  while (inner > 0 && pd[inner - 1] == od[inner - 1] && sd[inner - 1] == 1) {
    --inner;
    count *= static_cast<unsigned>(od[inner]);
  }

  long long launches = 1;
  for (int i = 0; i < inner; ++i) launches *= od[i];

  auto *partials = static_cast<const cufftComplex *>(partial.untyped_data());
  auto *spectra = static_cast<const cufftComplex *>(spectrum.untyped_data());
  auto *input = static_cast<cufftComplex *>(work->untyped_data());
  const unsigned per_block = module->config[5];
  const dim3 grid(static_cast<unsigned>((columns + per_block - 1) / per_block));
  const dim3 block(module->config[1], module->config[2], module->config[3]);
  for (long long g = 0; g < launches; ++g) {
    unsigned long long p_offset = 0, s_offset = 0;
    unsigned long long p_step = count * columns * rows, s_step = stride;
    long long rest = g;
    for (int i = inner - 1; i >= 0; --i) {
      const unsigned long long index = rest % od[i];
      rest /= od[i];
      if (pd[i] != 1) p_offset += index * p_step;
      if (sd[i] != 1) s_offset += index * s_step;
      p_step *= pd[i];
      s_step *= sd[i];
    }

    const void *p = partials + p_offset;
    const void *s = spectra + s_offset;
    void *w = input + g * count * stride;
    void *args[] = {&p, &s, &w, &rows, &columns, &count};
    const cudaError_t launched = cudaLaunchKernel(reinterpret_cast<const void *>(module->kernel),
                                                  grid, block, args, module->config[4], stream);
    if (launched != cudaSuccess) {
      return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(launched));
    }
  }

  // One inverse per rotation keeps the cuFFT work area to one volume.
  CachedPlan *plan;
  if (!GetPlan(n0, n1, n2, &plan)) {
    return ffi::Error(ffi::ErrorCode::kInternal, "cuFFT plan creation failed");
  }
  void *area = nullptr;
  if (plan->workspace_bytes != 0) {
    auto allocation = scratch.Allocate(plan->workspace_bytes, alignof(cufftComplex));
    if (!allocation.has_value()) {
      return ffi::Error(ffi::ErrorCode::kResourceExhausted, "cuFFT scratch allocation failed");
    }
    area = *allocation;
  }

  std::lock_guard<std::mutex> lock(plan->mu);
  if (cufftSetStream(plan->handle, stream) != CUFFT_SUCCESS) {
    return ffi::Error(ffi::ErrorCode::kInternal, "cufftSetStream failed");
  }
  if (area != nullptr && cufftSetWorkArea(plan->handle, area) != CUFFT_SUCCESS) {
    return ffi::Error(ffi::ErrorCode::kInternal, "cufftSetWorkArea failed");
  }

  auto *result = reinterpret_cast<cufftReal *>(out->untyped_data());
  for (long long k = 0; k < batch; ++k) {
    if (cufftExecC2R(plan->handle, input + k * stride, result + k * n0 * n1 * n2) !=
        CUFFT_SUCCESS) {
      return ffi::Error(ffi::ErrorCode::kInternal, "cufftExecC2R failed");
    }
  }
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(Correlate, Impl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<ffi::Buffer<ffi::C64>>()
                                  .Arg<ffi::Buffer<ffi::C64>>()
                                  .Ret<ffi::Buffer<ffi::F32>>()
                                  .Ret<ffi::Buffer<ffi::C64>>()
                                  .Attr<std::string_view>("kernel"));
