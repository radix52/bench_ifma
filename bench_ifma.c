/*
 * bench_ifma.c — AVX512-IFMA 整数積和ベンチマークハーネス
 *
 * 測定対象:
 *   (1) split_52bit: ビット詰め52bit列 → radix-2^52 (8 x 64bit lane) への展開
 *   (2) MAC カーネル比較:
 *       - scalar: unsigned __int128 による 64bit 積和 (ベースライン)
 *       - ifma:   vpmadd52luq / vpmadd52huq による 52bit 積和
 *
 * ビルド:
 *   gcc -O2 -march=icelake-server bench_ifma.c -o bench_ifma
 *   (または) gcc -O2 -mavx512f -mavx512bw -mavx512vl -mavx512ifma bench_ifma.c -o bench_ifma
 *
 * 実行 (IFMA対応CPU必須: Ice Lake以降 / Zen 4以降):
 *   ./bench_ifma [digits] [reps]
 *     digits: split_52bit のイテレーション数 (default 4096)
 *     reps:   計測の繰り返し回数              (default 1000)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <immintrin.h>

/* ---------------------------------------------------------------- utils */

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *xaligned_alloc(size_t align, size_t size)
{
    void *p = aligned_alloc(align, (size + align - 1) / align * align);
    if (!p) { fprintf(stderr, "alloc failed\n"); exit(1); }
    memset(p, 0, size);
    return p;
}

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint64_t rng_next(void)              /* xorshift64 */
{
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}

/* ------------------------------------------------ (1) split_52bit 展開 */
/*
 * 入力: 52bitごとにビット詰めされたバイト列 (1 iter = 52 byte 消費)
 * 出力: 各64bitレーンに52bit値を1つ格納した配列 (1 iter = 8 lane 生成)
 *
 * トリック:
 *   - 4レーン = 208bit = ちょうど13ワード(16bit) なので、
 *     レーン内ビットオフセットは {0,4,8,12} の周期4で循環する
 *   - vpermw (AVX512BW) で各レーンに必要な16bitワードx4を集め、
 *     可変シフト vpsrlvq + AND で位置合わせする
 */
static void split_52bit(const unsigned char *dataa, const unsigned char *datab,
                        uint64_t *resulta, uint64_t *resultb, unsigned int digits)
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
        /* 注意: 64byteロードに対し消費は52byte。バッファ末尾では
           12byteのオーバーリードが発生するため、呼び出し側で
           末尾に64byteのパディングを確保しておくこと。 */
        __m512i zmm_a = _mm512_loadu_si512(dataa + (size_t)52 * i);
        __m512i zmm_b = _mm512_loadu_si512(datab + (size_t)52 * i);

        zmm_a = _mm512_permutexvar_epi16(perm, zmm_a);
        zmm_b = _mm512_permutexvar_epi16(perm, zmm_b);

        zmm_a = _mm512_srlv_epi64(zmm_a, shift);
        zmm_b = _mm512_srlv_epi64(zmm_b, shift);

        zmm_a = _mm512_and_epi64(zmm_a, and52);
        zmm_b = _mm512_and_epi64(zmm_b, and52);

        _mm512_store_epi64(resulta + (size_t)8 * i, zmm_a);
        _mm512_store_epi64(resultb + (size_t)8 * i, zmm_b);
    }
}

/* 検証用リファレンス実装: ビット単位でスカラー抽出 */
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

/* -------------------------------------------- (2) MAC カーネル 2種 */

/* ベースライン: 64bit x 64bit -> 128bit 積和 (下位/上位を別々に集計) */
static void mac_scalar(const uint64_t *a, const uint64_t *b,
                       uint64_t *acc_lo, uint64_t *acc_hi, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        unsigned __int128 p = (unsigned __int128)a[i] * b[i];
        acc_lo[i & 7] += (uint64_t)p;
        acc_hi[i & 7] += (uint64_t)(p >> 64);
    }
}

/* IFMA: 52bit x 52bit -> 104bit 積和 (vpmadd52luq / vpmadd52huq) */
static void mac_ifma(const uint64_t *a, const uint64_t *b,
                     uint64_t *acc_lo, uint64_t *acc_hi, size_t n)
{
    __m512i lo = _mm512_load_epi64(acc_lo);
    __m512i hi = _mm512_load_epi64(acc_hi);
    for (size_t i = 0; i < n; i += 8) {
        __m512i va = _mm512_load_epi64(a + i);
        __m512i vb = _mm512_load_epi64(b + i);
        lo = _mm512_madd52lo_epu64(lo, va, vb);
        hi = _mm512_madd52hi_epu64(hi, va, vb);
    }
    _mm512_store_epi64(acc_lo, lo);
    _mm512_store_epi64(acc_hi, hi);
}

/* ------------------------------------------------------------- main */

int main(int argc, char **argv)
{
    if (!__builtin_cpu_supports("avx512ifma") ||
        !__builtin_cpu_supports("avx512bw")) {
        fprintf(stderr,
            "This CPU does not support AVX512-IFMA/BW.\n"
            "Run on Ice Lake+ Xeon (AWS c6i/m6i etc.) or Zen 4+.\n");
        return 1;
    }

    unsigned int digits = (argc > 1) ? (unsigned int)atoi(argv[1]) : 4096;
    int reps            = (argc > 2) ? atoi(argv[2]) : 1000;
    size_t n_lanes  = (size_t)digits * 8;          /* 展開後の要素数   */
    size_t in_bytes = (size_t)digits * 52 + 64;    /* +64: overread pad */

    unsigned char *ina = xaligned_alloc(64, in_bytes);
    unsigned char *inb = xaligned_alloc(64, in_bytes);
    uint64_t *outa = xaligned_alloc(64, n_lanes * 8);
    uint64_t *outb = xaligned_alloc(64, n_lanes * 8);
    uint64_t *acc_lo = xaligned_alloc(64, 8 * 8);
    uint64_t *acc_hi = xaligned_alloc(64, 8 * 8);

    for (size_t i = 0; i < (size_t)digits * 52; i++) {
        ina[i] = (unsigned char)rng_next();
        inb[i] = (unsigned char)rng_next();
    }

    /* --- 正当性検証: split_52bit をリファレンスと突き合わせ --- */
    split_52bit(ina, inb, outa, outb, digits);
    for (size_t i = 0; i < n_lanes; i++) {
        uint64_t ref = extract_52bit_ref(ina, i);
        if (outa[i] != ref) {
            fprintf(stderr, "split mismatch at %zu: got %016lx want %016lx\n",
                    i, outa[i], ref);
            return 1;
        }
    }
    printf("[verify] split_52bit: OK (%zu lanes)\n", n_lanes);

    /* --- ベンチ1: split_52bit --- */
    double t0 = now_sec();
    for (int r = 0; r < reps; r++)
        split_52bit(ina, inb, outa, outb, digits);
    double t1 = now_sec();
    double bytes = (double)digits * 52 * 2 * reps;
    printf("[bench] split_52bit : %8.3f ms total, %7.2f GB/s in-stream\n",
           (t1 - t0) * 1e3, bytes / (t1 - t0) / 1e9);

    /* --- ベンチ2: MAC scalar vs IFMA --- */
    memset(acc_lo, 0, 64); memset(acc_hi, 0, 64);
    t0 = now_sec();
    for (int r = 0; r < reps; r++)
        mac_scalar(outa, outb, acc_lo, acc_hi, n_lanes);
    t1 = now_sec();
    double ops = (double)n_lanes * reps;
    uint64_t sink_s = acc_lo[0] ^ acc_hi[7];
    printf("[bench] mac scalar  : %8.3f ms total, %7.2f Gmac/s\n",
           (t1 - t0) * 1e3, ops / (t1 - t0) / 1e9);

    memset(acc_lo, 0, 64); memset(acc_hi, 0, 64);
    t0 = now_sec();
    for (int r = 0; r < reps; r++)
        mac_ifma(outa, outb, acc_lo, acc_hi, n_lanes);
    t1 = now_sec();
    uint64_t sink_v = acc_lo[0] ^ acc_hi[7];
    printf("[bench] mac ifma    : %8.3f ms total, %7.2f Gmac/s\n",
           (t1 - t0) * 1e3, ops / (t1 - t0) / 1e9);

    /* DCE防止 (scalarは128bit積、ifmaは52bit積なので値自体は異なる) */
    printf("[sink] %016lx %016lx\n", sink_s, sink_v);
    printf("note: scalar=64x64->128bit, ifma=52x52->104bit MAC — "
           "per-op work differs; compare throughput in context.\n");

    free(ina); free(inb); free(outa); free(outb);
    free(acc_lo); free(acc_hi);
    return 0;
}
