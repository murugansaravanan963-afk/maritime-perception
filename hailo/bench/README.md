# CPU baseline benchmarks (Raspberry Pi 5)

Test vectors (30 real frames, 89 MB): download
[maritime6_test_vectors.zip](https://github.com/murugansaravanan963-afk/maritime-perception/releases/download/vectors-v1/maritime6_test_vectors.zip)
from the `vectors-v1` release and unzip it into `hailo/pi/`. `VECTOR_DIR` below is then `../pi/rtl_vectors`.

Build (single-threaded, same flags as `pi_efficiency.py` uses):

```
g++ -O3 -DNDEBUG -std=c++17 -o cpu_bench cpu_bench.cpp && g++ -O3 -DNDEBUG -std=c++17 -o prefilter_bench prefilter_bench.cpp
```

Run: `./cpu_bench VECTOR_DIR ITERATIONS WARMUP`, `./prefilter_bench VECTOR_DIR ITERATIONS WARMUP`, and for the
core power numbers `python3 pi_efficiency.py --vectors VECTOR_DIR` (Pi PMIC rails; optional `--meter-idle-w` /
`--meter-load-w` from a USB-C meter). `prefilter_bench.cpp` includes `cpu_bench.cpp`, so keep both in this folder.
