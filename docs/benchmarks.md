# Benchmark notes (2 vCPU cloud VM, Python 3.13, 20,000 synthetic calls)
Before batching (one predict_proba per call):  1 worker 277 calls/s (p95 5.5 ms); 4 workers on 2 cores 502 calls/s
After batching (one predict_proba per 256-call chunk): 1 worker 1,667 calls/s (p95 0.73 ms); 2 workers 2,755 calls/s (p95 0.66 ms)
=> 6.0x single-core speedup.
