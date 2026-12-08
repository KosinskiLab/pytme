// Real-input transforms as CPU custom calls on XLA's own thread pool.
//
// Copyright (c) 2026 European Molecular Biology Laboratory
//
// Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>

#define POCKETFFT_NO_MULTITHREADING
#include "pocketfft_hdronly.h"
#include "xla/ffi/api/ffi.h"

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>

namespace ffi = xla::ffi;
namespace pf = pocketfft;

namespace {

struct Work {
  size_t n = 0;
  std::function<void(size_t)> fn;
  std::atomic<size_t> next{0}, completed{0};
};

void Claim(Work& work) {
  size_t completed = 0;
  for (;;) {
    size_t i = work.next.fetch_add(1, std::memory_order_relaxed);
    if (i >= work.n) break;
    work.fn(i);
    ++completed;
  }
  if (completed) work.completed.fetch_add(completed);
}

void RunAll(ffi::ThreadPool& pool, size_t n, std::function<void(size_t)> fn) {
  if (n == 0) return;
  auto work = std::make_shared<Work>();
  work->n = n;
  work->fn = std::move(fn);
  int64_t threads = pool.num_threads();
  size_t helpers = threads > 1 ? std::min<size_t>(static_cast<size_t>(threads - 1), n - 1) : 0;
  for (size_t i = 0; i < helpers; ++i) pool.Schedule([work]() { Claim(*work); });
  Claim(*work);

  // Wait only for FFT blocks as XLA can defer queued helpers in a busy pool.
  while (work->completed.load() < n) std::this_thread::yield();
}

struct Dims {
  size_t batch = 1, n0 = 1, n1 = 1, n2 = 1, half = 1;
};

bool ReadDims(ffi::Span<const int64_t> d, int32_t rank, Dims* out) {
  const int nd = static_cast<int>(d.size());

  if ((rank != 2 && rank != 3) || nd < rank) return false;

  for (int i = 0; i < nd - rank; ++i) out->batch *= d[i];

  if (rank == 3) out->n0 = d[nd - 3];
  out->n1 = d[nd - 2];
  out->n2 = d[nd - 1];
  out->half = out->n2 / 2 + 1;
  return true;
}

// In place along the rows of `planes` contiguous `rows` x `cols` matrices.
void TransformRows(ffi::ThreadPool& pool, std::complex<float>* data, size_t planes,
                   size_t rows, size_t cols, bool forward) {
  if (rows < 2) return;

  const size_t parts = 4 * std::max<size_t>(1, pool.num_threads());
  const size_t blocks = std::max<size_t>(1, std::min(cols, (parts + planes - 1) / planes));
  const pf::stride_t stride = {static_cast<ptrdiff_t>(cols * sizeof(*data)),
                               static_cast<ptrdiff_t>(sizeof(*data))};

  RunAll(pool, planes * blocks, [&](size_t i) {
    const size_t plane = i / blocks, block = i % blocks;
    const size_t c0 = block * cols / blocks, c1 = (block + 1) * cols / blocks;
    if (c1 <= c0) return;

    std::complex<float>* at = data + plane * rows * cols + c0;
    pf::c2c<float>({rows, c1 - c0}, stride, stride, {0}, forward, at, at, 1.0f, 1);
  });
}

size_t LineBlocks(ffi::ThreadPool& pool, size_t lines) {
  return std::max<size_t>(1, std::min(lines, 4 * std::max<size_t>(1, pool.num_threads())));
}

ffi::Error Inverse(ffi::ThreadPool pool, ffi::AnyBuffer input,
                   ffi::Result<ffi::AnyBuffer> donated,
                   ffi::Result<ffi::AnyBuffer> output, int32_t rank) {
  Dims d;
  if (!ReadDims(output->dimensions(), rank, &d)) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "rank must be 2 or 3 and fit the output");
  }
  if (input.element_type() != ffi::C64 || output->element_type() != ffi::F32) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "expected complex64 in and float32 out");
  }

  auto* spectrum = static_cast<std::complex<float>*>(donated->untyped_data());
  const size_t lines = d.batch * d.n0 * d.n1;
  if (spectrum != input.untyped_data()) {
    std::memcpy(spectrum, input.untyped_data(), lines * d.half * sizeof(*spectrum));
  }

  auto* real = static_cast<float*>(output->untyped_data());
  TransformRows(pool, spectrum, d.batch, d.n0, d.n1 * d.half, pf::BACKWARD);
  TransformRows(pool, spectrum, d.batch * d.n0, d.n1, d.half, pf::BACKWARD);

  const size_t blocks = LineBlocks(pool, lines);
  const pf::stride_t in = {static_cast<ptrdiff_t>(d.half * 8), 8};
  const pf::stride_t out = {static_cast<ptrdiff_t>(d.n2 * 4), 4};
  RunAll(pool, blocks, [&](size_t i) {
    const size_t l0 = i * lines / blocks, l1 = (i + 1) * lines / blocks;
    if (l1 <= l0) return;

    pf::c2r<float>({l1 - l0, d.n2}, in, out, 1, pf::BACKWARD, spectrum + l0 * d.half,
                   real + l0 * d.n2, 1.0f, 1);
  });
  return ffi::Error::Success();
}

ffi::Error Forward(ffi::ThreadPool pool, ffi::AnyBuffer input,
                   ffi::Result<ffi::AnyBuffer> output, int32_t rank) {
  Dims d;
  if (!ReadDims(input.dimensions(), rank, &d)) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "rank must be 2 or 3 and fit the input");
  }
  if (input.element_type() != ffi::F32 || output->element_type() != ffi::C64) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "expected float32 in and complex64 out");
  }

  auto* real = static_cast<const float*>(input.untyped_data());
  auto* spectrum = static_cast<std::complex<float>*>(output->untyped_data());
  const size_t lines = d.batch * d.n0 * d.n1;

  const size_t blocks = LineBlocks(pool, lines);
  const pf::stride_t in = {static_cast<ptrdiff_t>(d.n2 * 4), 4};
  const pf::stride_t out = {static_cast<ptrdiff_t>(d.half * 8), 8};
  RunAll(pool, blocks, [&](size_t i) {
    const size_t l0 = i * lines / blocks, l1 = (i + 1) * lines / blocks;
    if (l1 <= l0) return;

    pf::r2c<float>({l1 - l0, d.n2}, in, out, 1, pf::FORWARD, real + l0 * d.n2,
                   spectrum + l0 * d.half, 1.0f, 1);
  });

  TransformRows(pool, spectrum, d.batch * d.n0, d.n1, d.half, pf::FORWARD);
  TransformRows(pool, spectrum, d.batch, d.n0, d.n1 * d.half, pf::FORWARD);
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(HostIrfftDonate, Inverse,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::ThreadPool>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int32_t>("rank"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(HostRfft, Forward,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::ThreadPool>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int32_t>("rank"));
