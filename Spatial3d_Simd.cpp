// spatial3d_simd.cpp — Complete WASM SIMD128 kernel for Spatial3D
// Build in GitHub Actions (or locally) with Emscripten:
//   emcc spatial3d_simd.cpp -O3 -msimd128 -fno-math-errno \
//     -sMODULARIZE=1 -sEXPORT_NAME=Spatial3D -sSINGLE_FILE=1 \
//     -sALLOW_MEMORY_GROWTH=1 \
//     -sEXPORTED_FUNCTIONS="['_malloc','_free','_sa_wasm_create','_sa_wasm_destroy','_sa_wasm_set_tables','_sa_wasm_set_head_pose','_sa_wasm_set_room','_sa_wasm_set_source_world','_sa_wasm_get_input_ptr','_sa_wasm_get_out_l_ptr','_sa_wasm_get_out_r_ptr','_sa_wasm_render']" \
//     -o spatial3d_simd.js

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

static constexpr int FS = 48000;
static constexpr int N  = 128;
static constexpr int H  = 128;
static constexpr int R  = 12;
static constexpr int TP = 128;
static constexpr int N_DIRS = 512;
static constexpr int FDN_P[8] = {701, 887, 1069, 1277, 1481, 1699, 1931, 2153};

struct SourceState {
  float hist[H] = {};
  float line[H + N] = {};
  float u[2 * R] = {};
  float tu[2 * R] = {};
  float half_itd = 0.0f;
  float dir[3] = {1.0f, 0.0f, 0.0f};
  float gain = 1.0f;
  float lp_alpha = 1.0f;
  float lp_state = 0.0f;
  int   primed = 0;
};

struct SpatialContext {
  int max_sources = 64;
  float head_radius = 0.0875f;
  float wet = 0.15f, rt = 0.55f, master_gain = 0.45f;
  float cur_wet = 0.15f, cur_gain = 0.0f, lim = 1.0f;

  std::vector<SourceState> srcs;
  std::vector<float> inputs; // max_sources * N

  alignas(16) float bus[2][R][N] = {};
  alignas(16) float fir[2][R][TP - 1 + N] = {};
  alignas(16) float xl[N] = {};
  alignas(16) float xr[N] = {};
  alignas(16) float out_l[N] = {};
  alignas(16) float out_r[N] = {};

  // 8-channel Householder FDN state
  std::vector<float> fdn_buf[8];
  int fdn_idx[8] = {};
  float fdn_lp[8] = {};
  float fdn_g[8] = {};

  // SVD tables (512*3 DIR + 512*2*12 U + 12*128 V)
  const float* dir_tbl = nullptr;
  const float* u_tbl = nullptr;
  const float* v_tbl = nullptr;
};

static inline float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

static inline float softclip(float v) {
  const float a = std::fabs(v);
  if (a < 0.9f) return v;
  const float s = v < 0.0f ? -1.0f : 1.0f;
  return s * (0.9f + 0.1f * std::tanh((a - 0.9f) * 10.0f));
}

// 4-point cubic Hermite fractional delay (matches JS DSP(T) rd() for <= 12 us ITD RMS)
static inline void hermite_read(const float* line, float* out, float d0, float dd) {
  for (int i = 0; i < N; ++i) {
    const float d = d0 + dd * (i + 1);
    const int k = static_cast<int>(std::floor(d));
    const float f = d - static_cast<float>(k);
    const int x = H + i - k;
    const float a = line[x + 1];
    const float b = line[x];
    const float c = line[x - 1];
    const float e = line[x - 2];
    const float c3 = (e - a) * (1.0f / 6.0f) + (b - c) * 0.5f;
    const float c2 = 0.5f * (a + c) - b;
    const float c1 = -a * (1.0f / 3.0f) - 0.5f * b + c - e * (1.0f / 6.0f);
    out[i] = ((c3 * f + c2) * f + c1) * f + b;
  }
}

static inline void ramp_add(float* out, const float* x, float g0, float g1) {
  const float dg = (g1 - g0) / static_cast<float>(N);
#ifdef __wasm_simd128__
  const v128_t step = wasm_f32x4_splat(dg * 4.0f);
  v128_t gv = wasm_f32x4_make(g0 + dg, g0 + 2.0f * dg, g0 + 3.0f * dg, g0 + 4.0f * dg);
  for (int i = 0; i < N; i += 4) {
    v128_t ov = wasm_v128_load(&out[i]);
    v128_t xv = wasm_v128_load(&x[i]);
    wasm_v128_store(&out[i], wasm_f32x4_add(ov, wasm_f32x4_mul(gv, xv)));
    gv = wasm_f32x4_add(gv, step);
  }
#else
  for (int i = 0; i < N; ++i) out[i] += (g0 + dg * (i + 1)) * x[i];
#endif
}

static inline void fir_convolve(const float* bf, const float* h, float* y) {
#ifdef __wasm_simd128__
  for (int n = 0; n < N; n += 4) {
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    v128_t acc2 = wasm_f32x4_splat(0.0f);
    v128_t acc3 = wasm_f32x4_splat(0.0f);
    const int o = TP - 1 + n;
    for (int j = 0; j < TP; j += 4) {
      const v128_t hv = wasm_v128_load(&h[j]);
      const v128_t b0 = wasm_f32x4_make(bf[o - j],     bf[o - j - 1], bf[o - j - 2], bf[o - j - 3]);
      const v128_t b1 = wasm_f32x4_make(bf[o + 1 - j], bf[o - j],     bf[o - j - 1], bf[o - j - 2]);
      const v128_t b2 = wasm_f32x4_make(bf[o + 2 - j], bf[o + 1 - j], bf[o - j],     bf[o - j - 1]);
      const v128_t b3 = wasm_f32x4_make(bf[o + 3 - j], bf[o + 2 - j], bf[o + 1 - j], bf[o - j]);
      acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(hv, b0));
      acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(hv, b1));
      acc2 = wasm_f32x4_add(acc2, wasm_f32x4_mul(hv, b2));
      acc3 = wasm_f32x4_add(acc3, wasm_f32x4_mul(hv, b3));
    }
    auto hsum = [](v128_t v) -> float {
      v128_t t = wasm_f32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
      t = wasm_f32x4_add(t, wasm_i32x4_shuffle(t, t, 1, 0, 3, 2));
      return wasm_f32x4_extract_lane(t, 0);
    };
    y[n]     += hsum(acc0);
    y[n + 1] += hsum(acc1);
    y[n + 2] += hsum(acc2);
    y[n + 3] += hsum(acc3);
  }
#else
  for (int n = 0; n < N; ++n) {
    float s = 0.0f;
    const int o = TP - 1 + n;
    for (int j = 0; j < TP; ++j) s += h[j] * bf[o - j];
    y[n] += s;
  }
#endif
}

static void near3(const float* dir_tbl, float x, float y, float z, int ni[3], float nw[3]) {
  float t0 = -2.0f, t1 = -2.0f, t2 = -2.0f;
  int i0 = 0, i1 = 0, i2 = 0;
  for (int d = 0; d < N_DIRS; ++d) {
    const float t = x * dir_tbl[d * 3] + y * dir_tbl[d * 3 + 1] + z * dir_tbl[d * 3 + 2];
    if (t > t2) {
      if (t > t1) {
        t2 = t1; i2 = i1;
        if (t > t0) { t1 = t0; i1 = i0; t0 = t; i0 = d; }
        else { t1 = t; i1 = d; }
      } else { t2 = t; i2 = d; }
    }
  }
  const float a = 1.0f / (2.0f * (1.0f - t0) + 1e-3f);
  const float b = 1.0f / (2.0f * (1.0f - t1) + 1e-3f);
  const float c = 1.0f / (2.0f * (1.0f - t2) + 1e-3f);
  const float q = a + b + c;
  ni[0] = i0; ni[1] = i1; ni[2] = i2;
  nw[0] = a / q; nw[1] = b / q; nw[2] = c / q;
}

extern "C" {

SpatialContext* sa_wasm_create(int max_sources) {
  auto* ctx = new SpatialContext();
  ctx->max_sources = std::max(1, max_sources);
  ctx->srcs.resize(ctx->max_sources);
  ctx->inputs.resize(ctx->max_sources * N, 0.0f);
  for (int m = 0; m < 8; ++m) {
    ctx->fdn_buf[m].assign(FDN_P[m], 0.0f);
    ctx->fdn_g[m] = std::pow(10.0f, -3.0f * FDN_P[m] / (ctx->rt * FS));
  }
  return ctx;
}

void sa_wasm_destroy(SpatialContext* ctx) { delete ctx; }

void sa_wasm_set_tables(SpatialContext* ctx, const float* tables_ptr) {
  if (!ctx || !tables_ptr) return;
  ctx->dir_tbl = tables_ptr;
  ctx->u_tbl   = tables_ptr + 1536;
  ctx->v_tbl   = tables_ptr + 13824;
}

void sa_wasm_set_head_pose(SpatialContext* ctx, float, float, float, float head_r) {
  if (ctx) ctx->head_radius = head_r;
}

void sa_wasm_set_room(SpatialContext* ctx, float wet, float rt, float gain) {
  if (!ctx) return;
  ctx->wet = wet;
  ctx->master_gain = gain;
  if (std::fabs(rt - ctx->rt) > 1e-4f) {
    ctx->rt = rt;
    for (int m = 0; m < 8; ++m)
      ctx->fdn_g[m] = std::pow(10.0f, -3.0f * FDN_P[m] / (rt * FS));
  }
}

void sa_wasm_set_source_world(SpatialContext* ctx, int idx, float dx, float dy, float dz, float gain, float lp_alpha) {
  if (!ctx || idx < 0 || idx >= ctx->max_sources) return;
  auto& s = ctx->srcs[idx];
  s.dir[0] = dx; s.dir[1] = dy; s.dir[2] = dz;
  s.gain = gain; s.lp_alpha = clampf(lp_alpha, 0.04f, 1.0f);
}

float* sa_wasm_get_input_ptr(SpatialContext* ctx, int idx) {
  return (ctx && idx >= 0 && idx < ctx->max_sources) ? &ctx->inputs[idx * N] : nullptr;
}

float* sa_wasm_get_out_l_ptr(SpatialContext* ctx) { return ctx ? ctx->out_l : nullptr; }
float* sa_wasm_get_out_r_ptr(SpatialContext* ctx) { return ctx ? ctx->out_r : nullptr; }

void sa_wasm_render(SpatialContext* ctx, int n_sources, int block_size) {
  if (!ctx || !ctx->dir_tbl || block_size != N) return;
  const int n_src = std::min(n_sources, ctx->max_sources);
  const float AL = 1.0f - std::exp(-static_cast<float>(N) / (0.012f * FS));
  const float tau = ctx->head_radius / 343.0f;

  std::memset(ctx->bus, 0, sizeof(ctx->bus));
  std::memset(ctx->out_l, 0, sizeof(ctx->out_l));
  std::memset(ctx->out_r, 0, sizeof(ctx->out_r));

  for (int i = 0; i < n_src; ++i) {
    auto& s = ctx->srcs[i];
    const float* in = &ctx->inputs[i * N];
    std::memcpy(s.line, s.hist, H * sizeof(float));
    // In-WASM 1-pole occlusion LPF
    const float a = s.lp_alpha;
    float y = s.lp_state;
    for (int n = 0; n < N; ++n) { y += a * (in[n] - y); s.line[H + n] = y; }
    s.lp_state = y;
    std::memcpy(s.hist, s.line + N, H * sizeof(float));

    const float r = std::sqrt(s.dir[0]*s.dir[0] + s.dir[1]*s.dir[1] + s.dir[2]*s.dir[2]) + 1e-12f;
    const float hy = clampf(s.dir[1] / r, -1.0f, 1.0f);
    const float ht = clampf(0.5f * tau * (std::asin(hy) + hy) * FS, -62.0f, 62.0f);

    int ni[3]; float nw[3];
    near3(ctx->dir_tbl, s.dir[0] / r, hy, s.dir[2] / r, ni, nw);
    for (int e = 0; e < 2; ++e)
      for (int k = 0; k < R; ++k)
        s.tu[e * R + k] = s.gain * (
          nw[0] * ctx->u_tbl[(ni[0] * 2 + e) * R + k] +
          nw[1] * ctx->u_tbl[(ni[1] * 2 + e) * R + k] +
          nw[2] * ctx->u_tbl[(ni[2] * 2 + e) * R + k]);

    if (!s.primed) { s.half_itd = ht; s.primed = 1; }
    const float he = s.half_itd + AL * (ht - s.half_itd);
    const float dh = (he - s.half_itd) / static_cast<float>(N);
    hermite_read(s.line, ctx->xl, 64.0f - s.half_itd, -dh);
    hermite_read(s.line, ctx->xr, 64.0f + s.half_itd,  dh);
    s.half_itd = he;

    for (int e = 0; e < 2; ++e) {
      const float* xs = e ? ctx->xr : ctx->xl;
      for (int k = 0; k < R; ++k) {
        const float u0 = s.u[e * R + k];
        const float u1 = u0 + AL * (s.tu[e * R + k] - u0);
        ramp_add(ctx->bus[e][k], xs, u0, u1);
        s.u[e * R + k] = u1;
      }
    }
  }

  for (int e = 0; e < 2; ++e) {
    float* out = e ? ctx->out_r : ctx->out_l;
    for (int k = 0; k < R; ++k) {
      float* bf = ctx->fir[e][k];
      std::memcpy(bf + TP - 1, ctx->bus[e][k], N * sizeof(float));
      fir_convolve(bf, ctx->v_tbl + k * TP, out);
      std::memmove(bf, bf + N, (TP - 1) * sizeof(float));
    }
  }

  // 8-channel Householder FDN + soft-clipping limiter
  const float we = ctx->cur_wet + AL * (ctx->wet - ctx->cur_wet);
  const float ge = ctx->cur_gain + AL * (ctx->master_gain - ctx->cur_gain);
  const float dw = (we - ctx->cur_wet) / N, dg = (ge - ctx->cur_gain) / N;

  for (int n = 0; n < N; ++n) {
    const float w = ctx->cur_wet + dw * (n + 1);
    const float sl = 0.35f * ctx->out_l[n], sr = 0.35f * ctx->out_r[n];
    const float wl[8] = {sl, sr, -sl, -sr, sl, -sr, -sl, sr};
    float ym[8], sum = 0.0f;
    for (int m = 0; m < 8; ++m) {
      const float y = 0.85f * ctx->fdn_buf[m][ctx->fdn_idx[m]] + ctx->fdn_lp[m];
      ctx->fdn_lp[m] = 0.15f * y;
      ym[m] = y * ctx->fdn_g[m];
      sum += ym[m];
    }
    const float hh = 0.25f * sum;
    for (int m = 0; m < 8; ++m) {
      ctx->fdn_buf[m][ctx->fdn_idx[m]] = wl[m] + (ym[m] - hh);
      if (++ctx->fdn_idx[m] == FDN_P[m]) ctx->fdn_idx[m] = 0;
    }
    const float rl = w * 0.5f * (ym[0] + ym[2] + ym[4] + ym[6]);
    const float rr = w * 0.5f * (ym[1] + ym[3] + ym[5] + ym[7]);
    const float gn = ctx->cur_gain + dg * (n + 1);
    const float L = gn * (ctx->out_l[n] + rl);
    const float Rr = gn * (ctx->out_r[n] + rr);
    const float pk = std::max(std::fabs(L), std::fabs(Rr));
    ctx->lim += (1.0f - ctx->lim) / (0.08f * FS);
    if (pk * ctx->lim > 0.95f) ctx->lim += (0.95f / pk - ctx->lim) * 0.5f;
    ctx->out_l[n] = softclip(L * ctx->lim);
    ctx->out_r[n] = softclip(Rr * ctx->lim);
  }
  ctx->cur_wet = we;
  ctx->cur_gain = ge;
}

} // extern "C"