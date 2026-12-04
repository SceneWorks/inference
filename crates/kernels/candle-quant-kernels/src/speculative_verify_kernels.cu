// On-device masked/penalized token sampling and exact speculative verification
// (SW-7356 AC1).
//
// Registered in `candle_quant_kernels::NVRTC_SOURCES` (`SPECULATIVE_VERIFY_KERNELS_SRC`).
// Every entry point uses only registers and `__shared__` memory (zero `.local` spills).
// NVRTC is invoked without SDK include paths, so this file is completely self-contained.

typedef unsigned int u32;
typedef unsigned long long u64;
static_assert(sizeof(u32) == 4, "u32 ABI");
static_assert(sizeof(u64) == 8, "u64 ABI");

#define SPEC_THREADS 1024
#define SPEC_WARPS 32
#define SPEC_FULL_MASK 0xffffffffu
#define SPEC_NO_INDEX 0xffffffffu
#define SPEC_NO_BUCKET 256u
#define SPEC_SPLITMIX_INC 0x9E3779B97F4A7C15ull
#define SPEC_FIX_ONE 1099511627776.0
#define SPEC_NEG_INF __uint_as_float(0xff800000u)

__device__ __forceinline__ float spec_splitmix_uniform(u64 z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return (float)(z >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ bool spec_is_nan(float v) { return v != v; }

__device__ __forceinline__ bool spec_is_finite(float v) {
    return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ bool spec_mask_allows(
    const u32* masks,
    u32 mask_words,
    u32 mask_idx,
    u32 col
) {
    if (mask_words == 0u || mask_idx == SPEC_NO_INDEX) return true;
    const u32 word_idx = col >> 5;
    if (word_idx >= mask_words) return false;
    const u32 w = masks[(u64)mask_idx * mask_words + word_idx];
    return ((w >> (col & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ bool spec_bitset_contains(
    const u32* bitset,
    u32 words,
    u32 col
) {
    if (words == 0u) return false;
    const u32 word_idx = col >> 5;
    if (word_idx >= words) return false;
    return ((bitset[word_idx] >> (col & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ float spec_weight_of(float x, float mx, float inv_t) {
    return expf((x - mx) * inv_t);
}

__device__ __forceinline__ u32 spec_key_of(float w) { return __float_as_uint(w); }

__device__ __forceinline__ u64 spec_fixed_of(float w) {
    return __double2ull_rz((double)w * SPEC_FIX_ONE);
}

__device__ __forceinline__ bool spec_kept_by(u32 key, u32 i, u32 t_key, u32 t_cut) {
    return key > t_key || (key == t_key && i <= t_cut);
}

template <typename T>
__device__ __forceinline__ T spec_warp_inclusive_scan(T v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        T n = __shfl_up_sync(SPEC_FULL_MASK, v, offset);
        if (lane >= offset) v += n;
    }
    return v;
}

template <typename T>
__device__ T spec_block_inclusive_scan(T v, T* scratch, T* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = spec_warp_inclusive_scan(v);
    if (lane == 31) scratch[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < SPEC_WARPS; ++w) {
            scratch[w] += scratch[w - 1];
        }
    }
    __syncthreads();
    if (warp > 0) v += scratch[warp - 1];
    *total = scratch[SPEC_WARPS - 1];
    __syncthreads();
    return v;
}

template <typename T>
__device__ T spec_block_sum(T v, T* scratch) {
    T total;
    spec_block_inclusive_scan(v, scratch, &total);
    return total;
}

__device__ u32 spec_block_min_u32(u32 v, u32* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        u32 o = __shfl_down_sync(SPEC_FULL_MASK, v, offset);
        if (o < v) v = o;
    }
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = scratch[lane];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            u32 o = __shfl_down_sync(SPEC_FULL_MASK, v, offset);
            if (o < v) v = o;
        }
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    u32 out = scratch[0];
    __syncthreads();
    return out;
}

__device__ void spec_block_argmax(float* value, u32* index, float* sv, u32* si) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float v = *value;
    u32 i = *index;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(SPEC_FULL_MASK, v, offset);
        u32 oi = __shfl_down_sync(SPEC_FULL_MASK, i, offset);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    if (lane == 0) { sv[warp] = v; si[warp] = i; }
    __syncthreads();
    if (warp == 0) {
        v = sv[lane];
        i = si[lane];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(SPEC_FULL_MASK, v, offset);
            u32 oi = __shfl_down_sync(SPEC_FULL_MASK, i, offset);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) { sv[0] = v; si[0] = i; }
    }
    __syncthreads();
    *value = sv[0];
    *index = si[0];
    __syncthreads();
}

__device__ __forceinline__ void spec_warp_histogram_add(
    u32 slot,
    u64 mass,
    u32* hist_count,
    u64* hist_mass
) {
    const u32 lane = threadIdx.x & 31;
    unsigned pending = __ballot_sync(SPEC_FULL_MASK, slot != SPEC_NO_BUCKET);
    while (pending) {
        const int leader = __ffs(pending) - 1;
        const u32 bucket = __shfl_sync(SPEC_FULL_MASK, slot, leader);
        const unsigned group = __ballot_sync(SPEC_FULL_MASK, slot == bucket);
        if (hist_mass) {
            u64 m = slot == bucket ? mass : 0;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                m += __shfl_xor_sync(SPEC_FULL_MASK, m, offset);
            }
            if (lane == (u32)leader) atomicAdd(&hist_mass[bucket], m);
        }
        if (lane == (u32)leader) atomicAdd(&hist_count[bucket], (u32)__popc(group));
        pending &= ~group;
    }
}

// Kernel 1: Copy [rows, vocab] F32 logits, applying optional packed u32 mask per row and
// optional base presence bitset + per-row extra presence token IDs (when `apply_presence != 0`).
// Grid: (ceil(vocab / 256), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void spec_prepare_masked_f32(
    const float* in_logits,
    u32 rows,
    u32 vocab,
    const u32* masks,
    u32 mask_words,
    const u32* row_mask_idx,
    const u32* pres_bitset,
    u32 pres_words,
    const u32* extra_pres_ids,
    const u32* extra_pres_offsets,
    float pres_penalty,
    u32 apply_presence,
    float* out_logits
) {
    const u32 row = blockIdx.y;
    const u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= vocab) return;

    const u32 mask_idx = row_mask_idx ? row_mask_idx[row] : row;
    if (!spec_mask_allows(masks, mask_words, mask_idx, col)) {
        out_logits[(u64)row * vocab + col] = SPEC_NEG_INF;
        return;
    }

    float v = in_logits[(u64)row * vocab + col];
    if (apply_presence && pres_penalty != 0.0f) {
        bool seen = spec_bitset_contains(pres_bitset, pres_words, col);
        if (!seen && extra_pres_offsets) {
            const u32 s = extra_pres_offsets[row];
            const u32 e = extra_pres_offsets[row + 1];
            for (u32 j = s; j < e; ++j) {
                if (extra_pres_ids[j] == col) {
                    seen = true;
                    break;
                }
            }
        }
        if (seen) v -= pres_penalty;
    }
    out_logits[(u64)row * vocab + col] = v;
}

// Kernel 2: Apply CTRL/HF repetition penalty per row over host-deduplicated token IDs.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void spec_apply_rep_penalty_f32(
    float* logits,
    u32 rows,
    u32 vocab,
    const u32* rep_ids,
    const u32* rep_offsets,
    float rep_penalty
) {
    const u32 row = blockIdx.x;
    if (row >= rows) return;
    const u32 start = rep_offsets[row];
    const u32 end = rep_offsets[row + 1];
    float* row_ptr = logits + (u64)row * vocab;
    for (u32 idx = start + threadIdx.x; idx < end; idx += blockDim.x) {
        const u32 tok = rep_ids[idx];
        if (tok < vocab) {
            const float v = row_ptr[tok];
            if (spec_is_finite(v)) {
                row_ptr[tok] = (v < 0.0f) ? (v * rep_penalty) : (v / rep_penalty);
            }
        }
    }
}

// Kernel 3: Apply presence penalty separately when repetition penalty ran first.
// Grid: (ceil(vocab / 256), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void spec_apply_pres_penalty_f32(
    float* logits,
    u32 rows,
    u32 vocab,
    const u32* pres_bitset,
    u32 pres_words,
    const u32* extra_pres_ids,
    const u32* extra_pres_offsets,
    float pres_penalty
) {
    const u32 row = blockIdx.y;
    const u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= vocab) return;

    float v = logits[(u64)row * vocab + col];
    if (v == SPEC_NEG_INF) return;
    bool seen = spec_bitset_contains(pres_bitset, pres_words, col);
    if (!seen && extra_pres_offsets) {
        const u32 s = extra_pres_offsets[row];
        const u32 e = extra_pres_offsets[row + 1];
        for (u32 j = s; j < e; ++j) {
            if (extra_pres_ids[j] == col) {
                seen = true;
                break;
            }
        }
    }
    if (seen) {
        logits[(u64)row * vocab + col] = v - pres_penalty;
    }
}

// Kernel 4: Masked/penalized greedy argmax OR temperature/top-k/top-p sampling AND/OR normalized
// target probability generation into `probs_out` `[rows, vocab]`.
// One block of 1024 threads per row. Zero `.local` memory.
extern "C" __global__ void spec_shape_and_sample_f32(
    const float* logits,
    u32 vocab,
    const u32* masks,
    u32 mask_words,
    const u32* row_mask_idx,
    float inv_t,
    u32 top_k,
    float top_p,
    u64 rng_state,
    float u_override,
    float* probs_out,
    u32* ids_out
) {
    __shared__ u32 hist_count[256];
    __shared__ u64 hist_mass[256];
    __shared__ u32 scan32[SPEC_WARPS];
    __shared__ u64 scan64[SPEC_WARPS];
    __shared__ float arg_v[SPEC_WARPS];
    __shared__ u32 arg_i[SPEC_WARPS];
    __shared__ u32 sel32[4];
    __shared__ u64 sel64;

    const u32 row = blockIdx.x;
    const u32 tid = threadIdx.x;
    const float* x = logits + (u64)row * vocab;
    const u32 mask_idx = row_mask_idx ? row_mask_idx[row] : row;

    float best = SPEC_NEG_INF;
    u32 best_i = SPEC_NO_INDEX;
    u32 first_allowed = SPEC_NO_INDEX;
    u32 nan_seen = 0;
    for (u32 i = tid; i < vocab; i += SPEC_THREADS) {
        if (!spec_mask_allows(masks, mask_words, mask_idx, i)) continue;
        if (first_allowed == SPEC_NO_INDEX) first_allowed = i;
        float v = x[i];
        if (spec_is_nan(v)) {
            nan_seen = 1;
        } else if (v > best) {
            best = v;
            best_i = i;
        }
    }
    const u32 nans = spec_block_sum<u32>(nan_seen, scan32);
    const u32 min_allowed = spec_block_min_u32(first_allowed, scan32);
    spec_block_argmax(&best, &best_i, arg_v, arg_i);
    if (best_i == SPEC_NO_INDEX) {
        best_i = (min_allowed != SPEC_NO_INDEX) ? min_allowed : 0u;
    }

    if (inv_t <= 0.0f || nans > 0 || !spec_is_finite(best)) {
        if (probs_out) {
            float* pout = probs_out + (u64)row * vocab;
            for (u32 i = tid; i < vocab; i += SPEC_THREADS) {
                pout[i] = (i == best_i) ? 1.0f : 0.0f;
            }
        }
        if (ids_out && tid == 0) ids_out[row] = best_i;
        return;
    }

    const float mx = best;
    const u32 seg = (vocab + SPEC_THREADS - 1) / SPEC_THREADS;
    const u32 seg_lo = min(tid * seg, vocab);
    const u32 seg_hi = min(seg_lo + seg, vocab);

    u32 k_key = 0, k_cut = SPEC_NO_INDEX;
    if (top_k > 0 && top_k < vocab) {
        u32 prefix = 0, mask = 0, remaining = top_k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (u32 b = tid; b < 256; b += SPEC_THREADS) hist_count[b] = 0;
            __syncthreads();
            for (u32 base = 0; base < vocab; base += SPEC_THREADS) {
                const u32 i = base + tid;
                u32 slot = SPEC_NO_BUCKET;
                if (i < vocab) {
                    const float xv = spec_mask_allows(masks, mask_words, mask_idx, i) ? x[i] : SPEC_NEG_INF;
                    u32 key = spec_key_of(spec_weight_of(xv, mx, inv_t));
                    if ((key & mask) == prefix) slot = (key >> shift) & 255u;
                }
                spec_warp_histogram_add(slot, 0, hist_count, 0);
            }
            __syncthreads();
            if (tid == 0) {
                u32 rem = remaining, digit = 0;
                for (int b = 255; b >= 0; --b) {
                    u32 c = hist_count[b];
                    if (rem <= c) { digit = (u32)b; break; }
                    rem -= c;
                }
                sel32[0] = digit;
                sel32[1] = rem;
            }
            __syncthreads();
            prefix |= sel32[0] << shift;
            mask |= 255u << shift;
            remaining = sel32[1];
            __syncthreads();
        }
        k_key = prefix;
        u32 count = 0;
        for (u32 i = seg_lo; i < seg_hi; ++i) {
            const float xv = spec_mask_allows(masks, mask_words, mask_idx, i) ? x[i] : SPEC_NEG_INF;
            if (spec_key_of(spec_weight_of(xv, mx, inv_t)) == k_key) ++count;
        }
        u32 total;
        const u32 incl = spec_block_inclusive_scan<u32>(count, scan32, &total);
        u32 seen = incl - count;
        if (seen < remaining && remaining <= incl) {
            for (u32 i = seg_lo; i < seg_hi; ++i) {
                const float xv = spec_mask_allows(masks, mask_words, mask_idx, i) ? x[i] : SPEC_NEG_INF;
                if (spec_key_of(spec_weight_of(xv, mx, inv_t)) == k_key && ++seen == remaining) {
                    sel32[2] = i;
                    break;
                }
            }
        }
        __syncthreads();
        k_cut = sel32[2];
        __syncthreads();
    }

    u32 p_key = 0, p_cut = SPEC_NO_INDEX;
    if (top_p < 1.0f) {
        u64 local = 0;
        for (u32 i = tid; i < vocab; i += SPEC_THREADS) {
            const float xv = spec_mask_allows(masks, mask_words, mask_idx, i) ? x[i] : SPEC_NEG_INF;
            float w = spec_weight_of(xv, mx, inv_t);
            if (spec_kept_by(spec_key_of(w), i, k_key, k_cut)) local += spec_fixed_of(w);
        }
        const u64 mass = spec_block_sum<u64>(local, scan64);
        const double threshold = (double)fmaxf(top_p, 0.0f) * (double)mass;
        const float log_floor = logf(0.5f * (1.0f - fmaxf(top_p, 0.0f)) / (float)vocab);
        u32 prefix = 0, mask = 0;
        u64 above = 0;
        u32 ties = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (u32 b = tid; b < 256; b += SPEC_THREADS) {
                hist_count[b] = 0;
                hist_mass[b] = 0;
            }
            __syncthreads();
            for (u32 base = 0; base < vocab; base += SPEC_THREADS) {
                const u32 i = base + tid;
                u32 slot = SPEC_NO_BUCKET;
                u64 f = 0;
                const bool allowed = (i < vocab) && spec_mask_allows(masks, mask_words, mask_idx, i);
                const float z = allowed ? (x[i] - mx) * inv_t : log_floor - 1.0f;
                if (z >= log_floor) {
                    float w = expf(z);
                    u32 key = spec_key_of(w);
                    if (spec_kept_by(key, i, k_key, k_cut) && (key & mask) == prefix) {
                        slot = (key >> shift) & 255u;
                        f = spec_fixed_of(w);
                    }
                }
                spec_warp_histogram_add(slot, f, hist_count, hist_mass);
            }
            __syncthreads();
            if (tid == 0) {
                u64 acc = above;
                u32 digit = SPEC_NO_INDEX, last = 0;
                for (int b = 255; b >= 0; --b) {
                    if (hist_count[b] == 0) continue;
                    last = (u32)b;
                    if ((double)(acc + hist_mass[b]) >= threshold) { digit = (u32)b; break; }
                    acc += hist_mass[b];
                }
                if (digit == SPEC_NO_INDEX) {
                    digit = last;
                    acc -= hist_mass[last];
                }
                sel32[0] = digit;
                sel32[1] = hist_count[digit];
                sel64 = acc;
            }
            __syncthreads();
            prefix |= sel32[0] << shift;
            mask |= 255u << shift;
            above = sel64;
            ties = sel32[1];
            __syncthreads();
        }
        p_key = prefix;
        const u64 f = spec_fixed_of(__uint_as_float(p_key));
        u32 need = ties;
        if (f > 0) {
            double more = (threshold - (double)above) / (double)f;
            need = more <= 1.0 ? 1u : (u32)ceil(more);
            if (need > ties) need = ties;
        }
        u32 count = 0;
        for (u32 i = seg_lo; i < seg_hi; ++i) {
            const float xv = spec_mask_allows(masks, mask_words, mask_idx, i) ? x[i] : SPEC_NEG_INF;
            u32 key = spec_key_of(spec_weight_of(xv, mx, inv_t));
            if (key == p_key && spec_kept_by(key, i, k_key, k_cut)) ++count;
        }
        u32 total;
        const u32 incl = spec_block_inclusive_scan<u32>(count, scan32, &total);
        u32 seen = incl - count;
        if (seen < need && need <= incl) {
            for (u32 i = seg_lo; i < seg_hi; ++i) {
                const float xv = spec_mask_allows(masks, mask_words, mask_idx, i) ? x[i] : SPEC_NEG_INF;
                u32 key = spec_key_of(spec_weight_of(xv, mx, inv_t));
                if (key == p_key && spec_kept_by(key, i, k_key, k_cut) && ++seen == need) {
                    sel32[2] = i;
                    break;
                }
            }
        }
        __syncthreads();
        p_cut = sel32[2];
        __syncthreads();
    }

    u64 local = 0;
    for (u32 i = seg_lo; i < seg_hi; ++i) {
        const float xv = spec_mask_allows(masks, mask_words, mask_idx, i) ? x[i] : SPEC_NEG_INF;
        float w = spec_weight_of(xv, mx, inv_t);
        u32 key = spec_key_of(w);
        if (spec_kept_by(key, i, k_key, k_cut) && spec_kept_by(key, i, p_key, p_cut)) {
            local += spec_fixed_of(w);
        }
    }
    if (tid == 0) sel32[3] = best_i;
    u64 kept_mass;
    const u64 incl = spec_block_inclusive_scan<u64>(local, scan64, &kept_mass);

    if (probs_out) {
        float* pout = probs_out + (u64)row * vocab;
        const double inv_mass = kept_mass > 0 ? (1.0 / (double)kept_mass) : 0.0;
        for (u32 i = seg_lo; i < seg_hi; ++i) {
            const float xv = spec_mask_allows(masks, mask_words, mask_idx, i) ? x[i] : SPEC_NEG_INF;
            float w = spec_weight_of(xv, mx, inv_t);
            u32 key = spec_key_of(w);
            if (kept_mass > 0 && spec_kept_by(key, i, k_key, k_cut) && spec_kept_by(key, i, p_key, p_cut)) {
                pout[i] = (float)((double)spec_fixed_of(w) * inv_mass);
            } else {
                pout[i] = (kept_mass == 0 && i == best_i) ? 1.0f : 0.0f;
            }
        }
    }

    if (ids_out) {
        const float u = u_override >= 0.0f
            ? u_override
            : spec_splitmix_uniform(rng_state + (u64)(row + 1) * SPEC_SPLITMIX_INC);
        const double target = (double)u * (double)kept_mass;
        u64 cum = incl - local;
        if (local > 0 && (double)cum <= target && (double)incl > target) {
            for (u32 i = seg_lo; i < seg_hi; ++i) {
                const float xv = spec_mask_allows(masks, mask_words, mask_idx, i) ? x[i] : SPEC_NEG_INF;
                float w = spec_weight_of(xv, mx, inv_t);
                u32 key = spec_key_of(w);
                if (!(spec_kept_by(key, i, k_key, k_cut) && spec_kept_by(key, i, p_key, p_cut))) {
                    continue;
                }
                u64 f = spec_fixed_of(w);
                if (f == 0) continue;
                cum += f;
                if ((double)cum > target) {
                    sel32[3] = i;
                    break;
                }
            }
        }
        __syncthreads();
        if (tid == 0) ids_out[row] = sel32[3];
    }
}

__device__ bool spec_is_stop_token(u32 tok, const u32* stop_ids, u32 num_stops) {
    for (u32 s = 0; s < num_stops; ++s) {
        if (stop_ids[s] == tok) return true;
    }
    return false;
}

__device__ float spec_sparse_weight(
    const u32* sparse_ids,
    const float* sparse_probs,
    u32 stride,
    u32 row,
    u32 tok
) {
    const u64 base = (u64)row * stride;
    float total = 0.0f;
    float hit = 0.0f;
    for (u32 j = 0; j < stride; ++j) {
        const float w = sparse_probs[base + j];
        if (w <= 0.0f) continue;
        total += w;
        if (sparse_ids[base + j] == tok) hit += w;
    }
    return (total > 0.0f) ? (hit / total) : 0.0f;
}

__device__ u32 spec_sample_prob_row_idx_order(
    const float* p_row,
    const float* q_dense_row,
    bool subtract_dense,
    double scale_p,
    u32 vocab,
    float u,
    u32 fallback,
    double* scan_d,
    double* blk_incl,
    u32* chosen_shared
) {
    const u32 tid = threadIdx.x;
    const u32 seg = (vocab + SPEC_THREADS - 1) / SPEC_THREADS;
    const u32 seg_lo = min(tid * seg, vocab);
    const u32 seg_hi = min(seg_lo + seg, vocab);

    double local = 0.0;
    for (u32 i = seg_lo; i < seg_hi; ++i) {
        float pv = fmaxf(0.0f, p_row[i]) * (float)scale_p;
        float rv = subtract_dense ? fmaxf(0.0f, pv - fmaxf(0.0f, q_dense_row[i])) : pv;
        local += (double)rv;
    }
    if (tid == 0) *chosen_shared = fallback;
    double total = 0.0;
    const double incl = spec_block_inclusive_scan<double>(local, scan_d, &total);
    blk_incl[tid] = incl;
    __syncthreads();
    if (total > 0.0) {
        const double target = (double)fmaxf(0.0f, fminf(u, 0.99999994f)) * total;
        double cum = (tid == 0u) ? 0.0 : blk_incl[tid - 1u];
        if (local > 0.0 && cum <= target && incl > target) {
            for (u32 i = seg_lo; i < seg_hi; ++i) {
                float pv = fmaxf(0.0f, p_row[i]) * (float)scale_p;
                float rv = subtract_dense ? fmaxf(0.0f, pv - fmaxf(0.0f, q_dense_row[i])) : pv;
                if (rv <= 0.0f) continue;
                cum += (double)rv;
                if (cum > target) {
                    *chosen_shared = i;
                    break;
                }
            }
        }
    }
    __syncthreads();
    u32 res = *chosen_shared;
    __syncthreads();
    return res;
}

// Kernel 5: Exact Leviathan/Chen linear speculative verification on-device.
// `out`: [k_drafts + 3] u32: [accepted, committed_len, committed[0..committed_len]].
// Launched as 1 block of 1024 threads. Zero `.local` memory.
extern "C" __global__ void spec_verify_linear_f32(
    float* p_probs,
    u32 k_drafts,
    u32 vocab,
    const u32* draft_ids,
    const u32* q_mode,
    const float* q_dense,
    const u32* q_sparse_ids,
    const float* q_sparse_probs,
    u32 q_sparse_stride,
    const u32* stop_ids,
    u32 num_stops,
    u64 rng_state,
    const float* u_override_buf,
    u32 use_u_buf,
    u32* out
) {
    __shared__ double scan_d[SPEC_WARPS];
    __shared__ double blk_incl[SPEC_THREADS];
    __shared__ u32 ctrl[4]; // [0]=accepted_flag, [1]=done_flag, [2]=chosen_tok, [3]=accepted_cnt
    __shared__ u32 out_len;

    const u32 tid = threadIdx.x;
    if (k_drafts == 0u || vocab == 0u) {
        if (tid == 0) { out[0] = 0u; out[1] = 0u; }
        return;
    }
    if (tid == 0) {
        ctrl[3] = 0;
        ctrl[1] = 0;
        out_len = 0;
    }
    __syncthreads();

    for (u32 i = 0; i < k_drafts; ++i) {
        const u32 d = draft_ids[i];
        const u32 mode = q_mode ? q_mode[i] : 0u;
        float u_acc = 0.0f;
        float u_res = 0.0f;
        if (tid == 0) {
            const float* p_row = p_probs + (u64)i * vocab;
            const float p_d = (d < vocab) ? fmaxf(0.0f, p_row[d]) : 0.0f;
            float q_d = 1.0f;
            if (mode == 1u) {
                const float* q_row = q_dense + (u64)i * vocab;
                q_d = (d < vocab) ? fmaxf(0.0f, q_row[d]) : 0.0f;
            } else if (mode == 2u) {
                q_d = spec_sparse_weight(q_sparse_ids, q_sparse_probs, q_sparse_stride, i, d);
            }
            const float accept_prob = (q_d > 0.0f) ? fminf(1.0f, p_d / q_d) : 1.0f;
            u_acc = use_u_buf
                ? u_override_buf[2u * i]
                : spec_splitmix_uniform(rng_state + (u64)(2u * i + 1u) * SPEC_SPLITMIX_INC);
            ctrl[0] = (u_acc < accept_prob) ? 1u : 0u;
        }
        __syncthreads();

        if (ctrl[0] == 1u) {
            if (tid == 0) {
                out[2u + out_len] = d;
                out_len += 1u;
                ctrl[3] += 1u;
                if (spec_is_stop_token(d, stop_ids, num_stops)) ctrl[1] = 1u;
            }
            __syncthreads();
            if (ctrl[1] != 0u) break;
            continue;
        }

        float* p_row = p_probs + (u64)i * vocab;
        if (mode == 0u) {
            if (tid == 0 && d < vocab) p_row[d] = 0.0f;
            __syncthreads();
        } else if (mode == 2u) {
            float sparse_sum = 0.0f;
            for (u32 j = 0; j < q_sparse_stride; ++j) {
                float w = q_sparse_probs[(u64)i * q_sparse_stride + j];
                if (w > 0.0f) sparse_sum += w;
            }
            if (sparse_sum > 0.0f) {
                for (u32 j = tid; j < q_sparse_stride; j += SPEC_THREADS) {
                    const u32 tok = q_sparse_ids[(u64)i * q_sparse_stride + j];
                    const float w = q_sparse_probs[(u64)i * q_sparse_stride + j];
                    if (tok < vocab && w > 0.0f) {
                        atomicAdd(&p_row[tok], -(w / sparse_sum));
                    }
                }
            }
            __syncthreads();
        }

        u_res = use_u_buf
            ? u_override_buf[2u * i + 1u]
            : spec_splitmix_uniform(rng_state + (u64)(2u * i + 2u) * SPEC_SPLITMIX_INC);
        const float* q_row = (mode == 1u) ? (q_dense + (u64)i * vocab) : 0;
        const u32 resampled = spec_sample_prob_row_idx_order(
            p_row,
            q_row,
            mode == 1u,
            1.0,
            vocab,
            u_res,
            d,
            scan_d,
            blk_incl,
            &ctrl[2]
        );
        if (tid == 0) {
            out[2u + out_len] = resampled;
            out_len += 1u;
            ctrl[1] = 1u;
        }
        __syncthreads();
        break;
    }

    if (ctrl[1] == 0u) {
        const u32 bonus_u_idx = 2u * k_drafts;
        const float u_bonus = use_u_buf
            ? u_override_buf[bonus_u_idx]
            : spec_splitmix_uniform(rng_state + (u64)(bonus_u_idx + 1u) * SPEC_SPLITMIX_INC);
        const float* p_bonus = p_probs + (u64)k_drafts * vocab;
        const u32 bonus = spec_sample_prob_row_idx_order(
            p_bonus,
            0,
            false,
            1.0,
            vocab,
            u_bonus,
            0u,
            scan_d,
            blk_incl,
            &ctrl[2]
        );
        if (tid == 0) {
            out[2u + out_len] = bonus;
            out_len += 1u;
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[0] = ctrl[3];
        out[1] = out_len;
    }
}

// Kernel 6: Exact stochastic tree verification (`walk_tree` + `accept_among_siblings`).
// Launched as 1 block of 1024 threads. Zero `.local` memory.
extern "C" __global__ void spec_verify_tree_f32(
    float* p_probs,
    float* res_scratch,
    u32 rows,
    u32 vocab,
    const u32* child_counts,
    const u32* child_offsets,
    const u32* children_flat,
    const u32* node_tokens,
    const u32* q_mode,
    const u32* q_dense_idx,
    const float* q_dense,
    const u32* q_sparse_idx,
    const u32* q_sparse_ids,
    const float* q_sparse_probs,
    u32 q_sparse_stride,
    const u32* stop_ids,
    u32 num_stops,
    u64 rng_state,
    const float* u_override_buf,
    u32 use_u_buf,
    u32* out
) {
    __shared__ double scan_d[SPEC_WARPS];
    __shared__ double blk_incl[SPEC_THREADS];
    __shared__ u32 s_ctrl[8];
    __shared__ double s_total_res;
    __shared__ u32 s_path[64];
    __shared__ u32 s_comm[64];

    const u32 tid = threadIdx.x;
    if (rows == 0u || rows > 64u || vocab == 0u) {
        if (tid == 0) { out[0] = 0u; out[1] = 0u; out[2] = 0u; }
        return;
    }
    if (tid == 0) {
        s_ctrl[0] = 0u;
        s_ctrl[1] = 0u;
        s_ctrl[2] = 1u;
        s_ctrl[3] = 0u;
        s_ctrl[4] = 0u;
        s_ctrl[6] = 0u;
        s_path[0] = 0u;
        s_total_res = 1.0;
    }
    __syncthreads();

    while (s_ctrl[6] == 0u) {
        const u32 row = s_ctrl[0];
        const u32 cnt = child_counts[row];
        const u32 off = child_offsets[row];
        if (tid == 0) {
            s_ctrl[5] = 0u;
            s_total_res = 1.0;
        }
        __syncthreads();

        float* p_row = p_probs + (u64)row * vocab;

        for (u32 ci = 0; ci < cnt; ++ci) {
            const u32 child = children_flat[off + ci];
            const u32 tok = node_tokens[child];
            u32 mode = q_mode ? q_mode[child] : 0u;
            const u32 d_idx = q_dense_idx ? q_dense_idx[child] : SPEC_NO_INDEX;
            const u32 s_idx = q_sparse_idx ? q_sparse_idx[child] : SPEC_NO_INDEX;
            const double cur_total = s_total_res;

            if (tid == 0) {
                const float p_raw = (tok < vocab) ? fmaxf(0.0f, p_row[tok]) : 0.0f;
                const float p_t = (cur_total > 0.0) ? (float)((double)p_raw / cur_total) : 0.0f;
                float q_t = 1.0f;
                if (mode == 1u && d_idx != SPEC_NO_INDEX) {
                    const float* q_row = q_dense + (u64)d_idx * vocab;
                    q_t = (tok < vocab) ? fmaxf(0.0f, q_row[tok]) : 0.0f;
                } else if (mode == 2u && s_idx != SPEC_NO_INDEX) {
                    q_t = spec_sparse_weight(
                        q_sparse_ids, q_sparse_probs, q_sparse_stride, s_idx, tok);
                }
                if (q_t <= 0.0f) {
                    mode = 0u;
                    q_t = 1.0f;
                }
                const float accept_prob = fminf(1.0f, p_t / q_t);
                const u32 uidx = s_ctrl[4];
                s_ctrl[4] = uidx + 1u;
                const float u = use_u_buf
                    ? u_override_buf[uidx]
                    : spec_splitmix_uniform(rng_state + (u64)(uidx + 1u) * SPEC_SPLITMIX_INC);
                s_ctrl[5] = (u < accept_prob) ? 1u : 0u;
                s_ctrl[7] = mode;
            }
            __syncthreads();

            if (s_ctrl[5] == 1u) {
                if (tid == 0) {
                    s_path[s_ctrl[2]] = child;
                    s_ctrl[2] += 1u;
                    s_comm[s_ctrl[3]] = tok;
                    s_ctrl[3] += 1u;
                    s_ctrl[1] += 1u;
                    if (spec_is_stop_token(tok, stop_ids, num_stops)) {
                        s_ctrl[6] = 1u;
                    } else {
                        s_ctrl[0] = child;
                    }
                }
                __syncthreads();
                break;
            }

            const u32 eff_mode = s_ctrl[7];
            const double scale = (cur_total > 0.0) ? (1.0 / cur_total) : 0.0;
            for (u32 v = tid; v < vocab; v += SPEC_THREADS) {
                res_scratch[v] = fmaxf(0.0f, p_row[v]) * (float)scale;
            }
            __syncthreads();
            if (eff_mode == 0u) {
                if (tid == 0 && tok < vocab) {
                    res_scratch[tok] = 0.0f;
                }
                __syncthreads();
            } else if (eff_mode == 2u && s_idx != SPEC_NO_INDEX) {
                float sparse_sum = 0.0f;
                for (u32 j = 0; j < q_sparse_stride; ++j) {
                    const float w = q_sparse_probs[(u64)s_idx * q_sparse_stride + j];
                    if (w > 0.0f) sparse_sum += w;
                }
                if (sparse_sum > 0.0f) {
                    for (u32 j = tid; j < q_sparse_stride; j += SPEC_THREADS) {
                        const u32 qtok = q_sparse_ids[(u64)s_idx * q_sparse_stride + j];
                        const float qw = q_sparse_probs[(u64)s_idx * q_sparse_stride + j];
                        if (qtok < vocab && qw > 0.0f) {
                            atomicAdd(&res_scratch[qtok], -(qw / sparse_sum));
                        }
                    }
                }
                __syncthreads();
            }
            const float* q_row = (eff_mode == 1u && d_idx != SPEC_NO_INDEX)
                ? (q_dense + (u64)d_idx * vocab)
                : 0;
            double next_local = 0.0;
            for (u32 v = tid; v < vocab; v += SPEC_THREADS) {
                float val = (eff_mode == 1u && q_row)
                    ? fmaxf(0.0f, res_scratch[v] - fmaxf(0.0f, q_row[v]))
                    : fmaxf(0.0f, res_scratch[v]);
                res_scratch[v] = val;
                next_local += (double)val;
            }
            const double next_total = spec_block_sum<double>(next_local, scan_d);
            if (next_total > 0.0) {
                for (u32 v = tid; v < vocab; v += SPEC_THREADS) {
                    p_row[v] = res_scratch[v];
                }
                if (tid == 0) s_total_res = next_total;
                __syncthreads();
            }
        }

        if (s_ctrl[6] != 0u) break;
        if (s_ctrl[5] == 0u) {
            float u = 0.0f;
            if (tid == 0) {
                const u32 uidx = s_ctrl[4];
                s_ctrl[4] = uidx + 1u;
                u = use_u_buf
                    ? u_override_buf[uidx]
                    : spec_splitmix_uniform(rng_state + (u64)(uidx + 1u) * SPEC_SPLITMIX_INC);
                s_ctrl[7] = __float_as_uint(u);
            }
            __syncthreads();
            u = __uint_as_float(s_ctrl[7]);
            const double scale = (s_total_res > 0.0) ? (1.0 / s_total_res) : 0.0;
            const u32 resampled = spec_sample_prob_row_idx_order(
                p_row,
                0,
                false,
                scale,
                vocab,
                u,
                0u,
                scan_d,
                blk_incl,
                &s_ctrl[7]
            );
            if (tid == 0) {
                s_comm[s_ctrl[3]] = resampled;
                s_ctrl[3] += 1u;
                s_ctrl[6] = 1u;
            }
            __syncthreads();
            break;
        }
    }

    if (tid == 0) {
        const u32 accepted = s_ctrl[1];
        const u32 plen = s_ctrl[2];
        const u32 clen = s_ctrl[3];
        out[0] = accepted;
        out[1] = plen;
        out[2] = clen;
        for (u32 i = 0; i < plen; ++i) {
            out[3u + i] = s_path[i];
        }
        for (u32 i = 0; i < clen; ++i) {
            out[3u + rows + i] = s_comm[i];
        }
    }
}
