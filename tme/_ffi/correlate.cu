// Fused correlation kernel, compiled at run time.
//
// Copyright (c) 2026 European Molecular Biology Laboratory
//
// Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>

#include <cufftdx.hpp>

namespace dx = cufftdx;

// LENGTH and ARCH come from the compile options, one module per first-axis length and architecture.
template <unsigned M>
using Plain = decltype(dx::Size<M>() + dx::Precision<float>() +
                       dx::Type<dx::fft_type::c2c>() + dx::Block());

template <unsigned M>
constexpr bool IsNative() {
  using FFT = decltype(Plain<M>() + dx::Direction<dx::fft_direction::forward>() + dx::SM<ARCH>());
  return !FFT::requires_workspace;
}

template <unsigned M, unsigned E>
constexpr bool Supported() {
  if constexpr (E == 0) {
    return false;
  } else {
    using FFT = decltype(Plain<M>() + dx::Direction<dx::fft_direction::forward>() +
                         dx::ElementsPerThread<E>());
    return dx::is_supported_v<FFT, ARCH>;
  }
}

template <unsigned M, unsigned E>
constexpr unsigned Down() {
  if constexpr (E == 0) {
    return 0;
  } else if constexpr (Supported<M, E>()) {
    return E;
  } else {
    return Down<M, E - 1>();
  }
}

template <unsigned M, unsigned E>
constexpr unsigned Up() {
  if constexpr (E > M) {
    return 0;
  } else if constexpr (Supported<M, E>()) {
    return E;
  } else {
    return Up<M, E + 1>();
  }
}

// The most elements per thread that leave a warp per transform, else the fewest supported.
template <unsigned M>
constexpr unsigned Elements() {
  constexpr unsigned down = Down<M, M / 32>();
  if constexpr (down != 0) {
    return down;
  } else {
    return Up<M, M / 32 + 1>();
  }
}

template <unsigned N, unsigned R>
constexpr unsigned Split() {
  if constexpr (R > 8) {
    return 0;
  } else if constexpr (N % R == 0) {
    if constexpr (IsNative<N / R>()) {
      return R;
    } else {
      return Split<N, R + 1>();
    }
  } else {
    return Split<N, R + 1>();
  }
}

// One transform per column when LENGTH is native, else LENGTH = R * M with R transforms of
// length M per column joined by one R-point butterfly. 0 if neither exists.
constexpr unsigned kRadix = Split<LENGTH, 1>();

// Columns per block, each needing R transforms.
template <unsigned R, unsigned N = LENGTH>
struct Plan {
  static constexpr unsigned M = N / R;
  using Base = decltype(Plain<M>() + dx::FFTsPerBlock<4 * R>() + dx::SM<ARCH>() +
                        dx::ElementsPerThread<Elements<M>()>());
  using Forward = decltype(Base() + dx::Direction<dx::fft_direction::forward>());
  using Inverse = decltype(Base() + dx::Direction<dx::fft_direction::inverse>());
};

template <class FFT>
__device__ inline void Store(const typename FFT::value_type *data, float2 *tile, unsigned row,
                             unsigned step, unsigned col, unsigned pitch, unsigned limit) {
  for (unsigned i = 0; i < FFT::elements_per_thread; ++i) {
    const unsigned m = threadIdx.x + i * FFT::stride;
    if (m < limit) tile[(m * step + row) * pitch + col] = make_float2(data[i].x, data[i].y);
  }
}

// The tile (N, F) goes to out (N, columns), F adjacent columns per row.
__device__ inline void Flush(const float2 *tile, float2 *out, unsigned long long columns,
                             unsigned long long first, unsigned width, unsigned pitch) {
  const unsigned threads = blockDim.x * blockDim.y;
  const unsigned tid = threadIdx.x + threadIdx.y * blockDim.x;
  const unsigned F = pitch - 1;
  for (unsigned i = tid; i < LENGTH * F; i += threads) {
    const unsigned r = i / F, c = i % F;
    if (c < width) out[r * columns + first + c] = tile[r * pitch + c];
  }
}

// partial (k, columns, rows), spectrum (columns, N), work (k, N, columns).
template <class FWD, class INV>
__device__ __forceinline__ void correlate_columns(const float2 *__restrict__ partial, const float2 *__restrict__ spectrum,
                           float2 *__restrict__ work, unsigned rows, unsigned long long columns,
                           unsigned batch) {
  using complex_type = typename FWD::value_type;
  constexpr unsigned E = FWD::elements_per_thread;
  constexpr unsigned F = FWD::ffts_per_block;
  extern __shared__ __align__(16) unsigned char smem[];
  float2 *tile = reinterpret_cast<float2 *>(smem);

  const unsigned long long first = static_cast<unsigned long long>(blockIdx.x) * F;
  const unsigned long long col = first + threadIdx.y;
  const bool live = col < columns;
  const unsigned width = static_cast<unsigned>(min(static_cast<unsigned long long>(F), columns - first));

  // The spectrum column stays in registers for every rotation of the batch.
  float2 kept[E];
  for (unsigned i = 0; i < E; ++i) {
    const unsigned r = threadIdx.x + i * FWD::stride;
    kept[i] = live && r < LENGTH ? spectrum[col * LENGTH + r] : make_float2(0.f, 0.f);
  }

  for (unsigned k = 0; k < batch; ++k) {
    const float2 *in = partial + (k * columns + (live ? col : 0)) * rows;
    complex_type data[FWD::storage_size];
    for (unsigned i = 0; i < E; ++i) {
      const unsigned r = threadIdx.x + i * FWD::stride;
      const float2 v = live && r < rows ? in[r] : make_float2(0.f, 0.f);
      data[i] = complex_type{v.x, v.y};
    }
    FWD().execute(data, smem);
    for (unsigned i = 0; i < E; ++i) {
      const float2 s = kept[i];
      const complex_type d = data[i];
      data[i] = complex_type{d.x * s.x + d.y * s.y, d.x * s.y - d.y * s.x};
    }
    INV().execute(data, smem);

    __syncthreads();
    Store<FWD>(data, tile, 0, 1, threadIdx.y, F + 1, LENGTH);
    __syncthreads();
    Flush(tile, work + k * columns * LENGTH, columns, first, width, F + 1);
    __syncthreads();
  }
}

// Decimation in time over R interleaved subsequences: X[k1 + M k2] sums W_N^(j k1) W_R^(j k2)
// Y_j[k1]. Forward butterfly, conjugate product and inverse butterfly share one pass.
template <class FWD, class INV, unsigned R>
__device__ __forceinline__ void correlate_split(const float2 *__restrict__ partial, const float2 *__restrict__ spectrum,
                         float2 *__restrict__ work, unsigned rows, unsigned long long columns,
                         unsigned batch) {
  using complex_type = typename FWD::value_type;
  constexpr unsigned M = dx::size_of<FWD>::value;
  constexpr unsigned E = FWD::elements_per_thread;
  constexpr unsigned F = FWD::ffts_per_block / R;
  constexpr unsigned P = F + 1;
  extern __shared__ __align__(16) unsigned char smem[];
  float2 *tile = reinterpret_cast<float2 *>(smem);

  const unsigned long long first = static_cast<unsigned long long>(blockIdx.x) * F;
  const unsigned c = threadIdx.y / R, j = threadIdx.y % R;
  const unsigned long long col = first + c;
  const bool live = col < columns;
  const unsigned width = static_cast<unsigned>(min(static_cast<unsigned long long>(F), columns - first));
  const unsigned threads = blockDim.x * blockDim.y;
  const unsigned tid = threadIdx.x + threadIdx.y * blockDim.x;

  for (unsigned k = 0; k < batch; ++k) {
    const float2 *in = partial + (k * columns + (live ? col : 0)) * rows;
    complex_type data[FWD::storage_size];
    for (unsigned i = 0; i < E; ++i) {
      const unsigned r = R * (threadIdx.x + i * FWD::stride) + j;
      const float2 v = live && r < rows ? in[r] : make_float2(0.f, 0.f);
      data[i] = complex_type{v.x, v.y};
    }
    FWD().execute(data, smem);
    __syncthreads();
    Store<FWD>(data, tile, j, R, c, P, M);
    __syncthreads();

    for (unsigned i = tid; i < M * F; i += threads) {
      const unsigned k1 = i % M, cc = i / M;
      const unsigned long long ccol = first + cc;
      if (ccol >= columns) continue;

      float2 y[R], z[R];
      for (unsigned jj = 0; jj < R; ++jj) {
        float sn, cs;
        sincospif(-2.f * static_cast<float>(jj * k1) / LENGTH, &sn, &cs);
        const float2 a = tile[(k1 * R + jj) * P + cc];
        y[jj] = make_float2(a.x * cs - a.y * sn, a.x * sn + a.y * cs);
      }

      for (unsigned k2 = 0; k2 < R; ++k2) {
        float2 x = make_float2(0.f, 0.f);
        for (unsigned jj = 0; jj < R; ++jj) {
          float sn, cs;
          sincospif(-2.f * static_cast<float>((jj * k2) % R) / R, &sn, &cs);
          x.x += y[jj].x * cs - y[jj].y * sn;
          x.y += y[jj].x * sn + y[jj].y * cs;
        }
        const float2 s = spectrum[ccol * LENGTH + k1 + M * k2];
        z[k2] = make_float2(x.x * s.x + x.y * s.y, x.x * s.y - x.y * s.x);
      }

      for (unsigned jj = 0; jj < R; ++jj) {
        float2 v = make_float2(0.f, 0.f);
        for (unsigned k2 = 0; k2 < R; ++k2) {
          float sn, cs;
          sincospif(2.f * static_cast<float>((jj * k2) % R) / R, &sn, &cs);
          v.x += z[k2].x * cs - z[k2].y * sn;
          v.y += z[k2].x * sn + z[k2].y * cs;
        }
        float sn, cs;
        sincospif(2.f * static_cast<float>(jj * k1) / LENGTH, &sn, &cs);
        tile[(k1 * R + jj) * P + cc] = make_float2(v.x * cs - v.y * sn, v.x * sn + v.y * cs);
      }
    }
    __syncthreads();

    for (unsigned i = 0; i < E; ++i) {
      const unsigned k1 = threadIdx.x + i * FWD::stride;
      if (k1 < M) {
        const float2 v = tile[(k1 * R + j) * P + c];
        data[i] = complex_type{v.x, v.y};
      }
    }
    __syncthreads();
    INV().execute(data, smem);
    __syncthreads();
    Store<FWD>(data, tile, j, R, c, P, M);
    __syncthreads();
    Flush(tile, work + k * columns * LENGTH, columns, first, width, P);
    __syncthreads();
  }
}

template <bool C, class A, class B>
struct Pick {
  using type = A;
};
template <class A, class B>
struct Pick<false, A, B> {
  using type = B;
};

// Lengths without a kernel compile a stub on a native length, reported as unsupported.
constexpr unsigned kSplit = kRadix == 0 ? 1 : kRadix;
using Chosen = typename Pick<kRadix == 0, Plan<1, 64>, Plan<kSplit>>::type;
using FWD = typename Chosen::Forward;
using INV = typename Chosen::Inverse;
constexpr unsigned kColumns = FWD::ffts_per_block / kSplit;
constexpr unsigned kTransform = FWD::shared_memory_size > INV::shared_memory_size
                                    ? FWD::shared_memory_size
                                    : INV::shared_memory_size;
constexpr unsigned kTile = LENGTH * (kColumns + 1) * sizeof(float2);

// Supported, block shape, dynamic shared memory and columns per block, read by the host.
extern "C" __device__ unsigned correlate_config[6] = {
    kRadix != 0,       FWD::block_dim.x, FWD::block_dim.y, FWD::block_dim.z,
    kTile > kTransform ? kTile : kTransform, kColumns};

extern "C" __launch_bounds__(FWD::max_threads_per_block) __global__
    void correlate(const float2 *__restrict__ partial, const float2 *__restrict__ spectrum,
                   float2 *__restrict__ work, unsigned rows, unsigned long long columns,
                   unsigned batch) {
  if constexpr (kRadix == 1) {
    correlate_columns<FWD, INV>(partial, spectrum, work, rows, columns, batch);
  } else if constexpr (kRadix > 1) {
    correlate_split<FWD, INV, kRadix>(partial, spectrum, work, rows, columns, batch);
  }
}
