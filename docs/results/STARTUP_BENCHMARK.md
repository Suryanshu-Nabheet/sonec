# Runtime startup benchmark

Measured 2026-12-28 on the 153-file Sonec checkout in the Linux cloud
environment. Command:

```bash
python scripts/benchmark_runtime_startup.py --workspace . --repeats 5
```

| Measurement | Median |
| --- | ---: |
| Runtime construction with lazy indexing | 18.90 ms |
| Standalone full repository index build | 1,443.01 ms |
| Estimated runtime construction with eager indexing | 1,461.91 ms |

The eager figure is an estimate: it adds the measured runtime-construction
median to the standalone index-build median, matching the old startup flow.
This measures harness startup only; it says nothing about model generation
latency or coding capability. Results vary with filesystem cache and workspace
size. The script prints raw samples and environment details for reproduction.
