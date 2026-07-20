/*
 * compare_split.c — split_52bit 実装比較ハーネス
 *   human: vpermw (AVX512BW) + 周期4シフト  [radix52 オリジナル]
 *   ai:    vpermb (AVX512VBMI) + 周期2シフト [Sonnet 5, Opus 4.8 生成]
 *
 * 公平のため両者とも入力1ストリーム版に統一。
 * build: gcc -O2 -march=icelake-server compare_split.c -o compare_split
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <immintrin.h>

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *xaligned_alloc(size_t align, size_t size)
{
    void *p = aligned_alloc(align, (size + align - 1) / align * align);
    if (!p) { fprintf(stderr, "allocsonnetailed\n"); exit(1); }
    memset(p, 0, size);
    return p;
}

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint64_t rng_next(void)
{
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}

/* ---------------- human: vpermw + {12,8,4,0} 周期4 ---------------- */
static void split_52bit_human(const unsigned char *data, uint64_t *result,
                              unsigned int digits)
{
    const __m512i perm = _mm512_set_epi16(25, 24, 23, 22,
                                          22, 21, 20, 19,
                                          19, 18, 17, 16,
                                          16, 15, 14, 13,
                                          12, 11, 10,  9,
                                           9,  8,  7,  6,
                                           6,  5,  4,  3,
                                           3,  2,  1,  0);
    const __m512i shift = _mm512_set_epi64(12, 8, 4, 0, 12, 8, 4, 0);
    const __m512i and52 = _mm512_set1_epi64(0x000fffffffffffffULL);

    for (unsigned int i = 0; i < digits; i++) {
        __m512i z = _mm512_loadu_si512(data + (size_t)52 * i);
        z = _mm512_permutexvar_epi16(perm, z);
        z = _mm512_srlv_epi64(z, shift);
        z = _mm512_and_epi64(z, and52);
        _mm512_store_epi64(result + (size_t)8 * i, z);
    }
}

/* ---------------- sonnet: vpermb + {0,4} 周期2 (Sonnet 5 原文ママ) ------- */
void split_52bit_sonnet(const unsigned char *data, uint64_t *result,
                    unsigned int digits)
{
    _Alignas(64) static const uint8_t perm_idx[64] = {
        /* k=0, B=0  */  0,  1,  2,  3,  4,  5,  6,  7,
        /* k=1, B=6  */  6,  7,  8,  9, 10, 11, 12, 13,
        /* k=2, B=13 */ 13, 14, 15, 16, 17, 18, 19, 20,
        /* k=3, B=19 */ 19, 20, 21, 22, 23, 24, 25, 26,
        /* k=4, B=26 */ 26, 27, 28, 29, 30, 31, 32, 33,
        /* k=5, B=32 */ 32, 33, 34, 35, 36, 37, 38, 39,
        /* k=6, B=39 */ 39, 40, 41, 42, 43, 44, 45, 46,
        /* k=7, B=45 */ 45, 46, 47, 48, 49, 50, 51, 52,
    };
    _Alignas(64) static const uint64_t shift_amt[8] = {
        0, 4, 0, 4, 0, 4, 0, 4
    };

    const __m512i vperm   = _mm512_load_si512((const void *)perm_idx);
    const __m512i vshift  = _mm512_load_si512((const void *)shift_amt);
    const __m512i vmask52 = _mm512_set1_epi64(0xFFFFFFFFFFFFFULL);

    for (unsigned int d = 0; d < digits; ++d) {
        __m512i in = _mm512_loadu_si512(
            (const void *)(data + (size_t)d * 52));
        __m512i windows = _mm512_permutexvar_epi8(vperm, in);
        __m512i shifted = _mm512_srlv_epi64(windows, vshift);
        __m512i out = _mm512_and_si512(shifted, vmask52);
        _mm512_store_si512((void *)(result + (size_t)d * 8), out);
    }
}


/* ---------------- opus: vpermb + loadu定数 (Opus 4.8 原文ママ) ------- */
static void split_52bit_opus(const unsigned char *data, uint64_t *result,
                             unsigned int digits)
{
    static const uint8_t perm_bytes[64] = {
         0,  1,  2,  3,  4,  5,  6,  7,
         6,  7,  8,  9, 10, 11, 12, 13,
        13, 14, 15, 16, 17, 18, 19, 20,
        19, 20, 21, 22, 23, 24, 25, 26,
        26, 27, 28, 29, 30, 31, 32, 33,
        32, 33, 34, 35, 36, 37, 38, 39,
        39, 40, 41, 42, 43, 44, 45, 46,
        45, 46, 47, 48, 49, 50, 51, 52
    };
    static const uint64_t shift_cnt[8] = {0, 4, 0, 4, 0, 4, 0, 4};
    const __m512i perm   = _mm512_loadu_si512((const void *)perm_bytes);
    const __m512i shift  = _mm512_loadu_si512((const void *)shift_cnt);
    const __m512i mask52 = _mm512_set1_epi64(0x000FFFFFFFFFFFFFULL);
    for (unsigned int b = 0; b < digits; ++b) {
        __m512i raw      = _mm512_loadu_si512((const void *)(data + (size_t)b * 52));
        __m512i gathered = _mm512_permutexvar_epi8(perm, raw);
        __m512i shifted  = _mm512_srlv_epi64(gathered, shift);
        __m512i out      = _mm512_and_si512(shifted, mask52);
        _mm512_store_si512((void *)(result + (size_t)b * 8), out);
    }
}

/* ---------------- reference: ビット単位スカラー抽出 ---------------- */
static uint64_t extract_52bit_ref(const unsigned char *data, size_t idx)
{
    size_t bitpos = idx * 52;
    uint64_t v = 0;
    for (int b = 0; b < 52; b++) {
        size_t p = bitpos + b;
        v |= (uint64_t)((data[p >> 3] >> (p & 7)) & 1u) << b;
    }
    return v;
}

typedef void (*split_fn)(const unsigned char *, uint64_t *, unsigned int);

static int verify(const char *name, split_fn fn,
                  const unsigned char *in, uint64_t *out, unsigned int digits)
{
    size_t n = (size_t)digits * 8;
    memset(out, 0xAA, n * 8);
    fn(in, out, digits);
    for (size_t i = 0; i < n; i++) {
        uint64_t ref = extract_52bit_ref(in, i);
        if (out[i] != ref) {
            printf("[verify] %-6s: FAIL at lane %zu (got %016lx want %016lx)\n",
                   name, i, out[i], ref);
            return 0;
        }
    }
    printf("[verify] %-6s: OK (%zu lanes)\n", name, n);
    return 1;
}

static void bench(const char *name, split_fn fn,
                  const unsigned char *in, uint64_t *out,
                  unsigned int digits, int reps)
{
    fn(in, out, digits);                       /* warmup */
    double best = 1e30;
    for (int trial = 0; trial < 5; trial++) {  /* best-of-5 で外乱を除く */
        double t0 = now_sec();
        for (int r = 0; r < reps; r++)
            fn(in, out, digits);
        double t = now_sec() - t0;
        if (t < best) best = t;
    }
    double bytes = (double)digits * 52 * reps;
    printf("[bench] %-6s: %8.3f ms/best, %7.2f GB/s in-stream\n",
           name, best * 1e3, bytes / best / 1e9);
}

int main(int argc, char **argv)
{
    if (!__builtin_cpu_supports("avx512ifma") ||
        !__builtin_cpu_supports("avx512bw")   ||
        !__builtin_cpu_supports("avx512vbmi")) {
        fprintf(stderr, "need AVX512 BW+VBMI+IFMA (Ice Lake+/Zen4+)\n");
        return 1;
    }

    unsigned int digits = (argc > 1) ? (unsigned int)atoi(argv[1]) : 8192;
    int reps            = (argc > 2) ? atoi(argv[2]) : 500;
    size_t in_bytes = (size_t)digits * 52 + 64;
    size_t n_lanes  = (size_t)digits * 8;

    unsigned char *in = xaligned_alloc(64, in_bytes);
    uint64_t *out = xaligned_alloc(64, n_lanes * 8);
    for (size_t i = 0; i < (size_t)digits * 52; i++)
        in[i] = (unsigned char)rng_next();

    int ok = 1;
    ok &= verify("human",  split_52bit_human,  in, out, digits);
    ok &= verify("sonnet", split_52bit_sonnet, in, out, digits);
    ok &= verify("opus",   split_52bit_opus,   in, out, digits);
    if (!ok) return 1;

    bench("human",  split_52bit_human,  in, out, digits, reps);
    bench("sonnet", split_52bit_sonnet, in, out, digits, reps);
    bench("opus",   split_52bit_opus,   in, out, digits, reps);

    free(in); free(out);
    return 0;
}
