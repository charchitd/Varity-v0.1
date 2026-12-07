# Table 3: Computational Cost & Latency Tradeoff Analysis

| Method | Avg Tokens/Sample | Avg Latency (ms) | Est. Cost ($/1k samples) | Macro F1 |
|:---|:---:|:---:|:---:|:---:|
| **Varity (d=0)** | 2722 | 7775 ms | $0.6806 | **0.64** |
| **Varity (d=1)** | 3996 | 8884 ms | $0.9991 | **0.68** |
| **Varity (d=2)** | 5126 | 10183 ms | $1.2817 | **0.62** |
| **No verification** | 188 | 1673 ms | $0.0471 | **0.65** |
| **SelfCheckGPT** | 352 | 1378 ms | $0.0881 | **0.78** |
| **CoVe** | 1177 | 7480 ms | $0.2943 | **0.60** |