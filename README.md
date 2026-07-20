# bench_ifma

*[日本語](#日本語) | [English](#english)*

---

## 日本語

AVX512-IFMA (`vpmadd52luq` / `vpmadd52huq`) を用いた整数積和演算の実装とベンチマーク。

52ビット基数(radix-2^52)表現への変換を含む、多倍長整数演算向けの実験コードです。

解説記事: https://zenn.dev/radix52/articles/10fc1c5be1c744

### 内容

- `split_52bit`: 64ビット整数配列を、AVX512BW(`vpermw`)と可変シフトを用いて radix-2^52 表現に変換する
- `mac_scalar` / `mac_ifma`: 64bit スカラー積和 と 52bit IFMA 積和 のベンチマーク比較

### ビルド

```sh
gcc -O2 -mavx512f -mavx512bw -mavx512vl -mavx512ifma bench_ifma.c -o bench_ifma
```

AVX512-IFMA対応CPU(Intel Ice Lake以降 / AMD Zen 4以降)が必要です。
実行時に `__builtin_cpu_supports` で対応チェックを行い、非対応の場合はエラー終了します。

### 実行

```sh
./bench_ifma [digits] [reps]
```

- `digits`: `split_52bit` のイテレーション数 (default: 4096)
- `reps`: 各ベンチマークの繰り返し回数 (default: 1000)

起動時に `split_52bit` の出力をビット単位のリファレンス実装と突き合わせて検証し、
`[verify] split_52bit: OK` が出力されてからベンチマークが実行されます。

### 実行例

```
$ ./bench_ifma 8192 500
[verify] split_52bit: OK (65536 lanes)
[bench] split_52bit :   28.829 ms total,   14.78 GB/s in-stream
[bench] mac scalar  :   32.465 ms total,    1.01 Gmac/s
[bench] mac ifma    :    4.914 ms total,    6.67 Gmac/s
```

(AWS EC2 c6i.large, Ice Lake世代Xeon, Amazon Linux 2023, gcc 11.5.0 -O2 での実測)

### ライセンス

MIT License

---

## English

An implementation and benchmark of integer multiply-add using AVX512-IFMA
(`vpmadd52luq` / `vpmadd52huq`).

Includes conversion to radix-2^52 representation, aimed at multi-precision
integer arithmetic workloads.

Write-up: (link to article, to be added)

### Contents

- `split_52bit`: converts an array of 64-bit integers into radix-2^52
  representation using AVX512BW (`vpermw`) and variable shifts
- `mac_scalar` / `mac_ifma`: benchmark comparing 64-bit scalar multiply-add
  against 52-bit IFMA multiply-add

### Build

```sh
gcc -O2 -mavx512f -mavx512bw -mavx512vl -mavx512ifma bench_ifma.c -o bench_ifma
```

Requires a CPU with AVX512-IFMA support (Intel Ice Lake or later / AMD Zen 4
or later). The binary checks support at runtime via `__builtin_cpu_supports`
and exits with an error if unsupported.

### Run

```sh
./bench_ifma [digits] [reps]
```

- `digits`: number of iterations for `split_52bit` (default: 4096)
- `reps`: number of repetitions for each benchmark (default: 1000)

On startup, the output of `split_52bit` is checked against a bit-level
reference implementation; benchmarks run only after `[verify] split_52bit: OK`
is printed.

### Example output

```
$ ./bench_ifma 8192 500
[verify] split_52bit: OK (65536 lanes)
[bench] split_52bit :   28.829 ms total,   14.78 GB/s in-stream
[bench] mac scalar  :   32.465 ms total,    1.01 Gmac/s
[bench] mac ifma    :    4.914 ms total,    6.67 Gmac/s
```

(Measured on AWS EC2 c6i.large, Ice Lake-generation Xeon, Amazon Linux 2023,
gcc 11.5.0, `-O2`)

### License

MIT License

