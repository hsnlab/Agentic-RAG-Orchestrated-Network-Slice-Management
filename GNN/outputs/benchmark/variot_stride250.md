## Benchmark variot (test split, served predictions, stride 250)

| Method | Runs | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ |
|---|---|---|---|---|---|
| Global mean | 1 | 1.822 | -0.000 | 0.0 | 0.0 |
| Historical mean | 1 | 0.263 | 0.944 | 26.2 | 0.0 |
| Persistence | 1 | 0.241 | 0.944 | 48.6 | 0.0 |
| Ridge (node features) | 1 | 0.526 | 0.867 | 17.6 | 2.2 |
| Random forest (node features) | 3 | 0.247 ± 0.001 | 0.948 ± 0.000 | 14.4 ± 0.9 | 0.0 ± 0.0 |
| GraphSAGE, no LSTM | 3 | 0.204 ± 0.002 | 0.952 ± 0.000 | 19.9 ± 3.0 | 4.9 ± 1.4 |
| AHSTGNN (Wang et al. 2023), adapted | 3 | 0.188 ± 0.002 | 0.952 ± 0.002 | 27.6 ± 6.5 | 5.6 ± 2.7 |
| NetFlow masked graph autoencoder (2026), re-implemented | 3 | 0.685 ± 0.021 | 0.791 ± 0.007 | 10.2 ± 4.1 | 5.7 ± 2.0 |
| Fused GNN+LSTM (two-stage), lambda=0 | 3 | 0.203 ± 0.003 | 0.953 ± 0.000 | 26.2 ± 4.3 | 3.7 ± 2.1 |
| Fused GNN+LSTM (two-stage), lambda=0.1 | 3 | 0.205 ± 0.002 | 0.952 ± 0.000 | 12.1 ± 2.8 | 8.5 ± 0.5 |
| Fused GNN+LSTM (two-stage), lambda=1 | 3 | 0.203 ± 0.001 | 0.953 ± 0.001 | 13.1 ± 2.5 | 5.3 ± 3.1 |
| Ground truth (reference) | – | 0 | 1 | 19.8 | 0.0 |

## Consistency weight λ (fused GNN+LSTM, two-stage, test split, stride 250)

| λ | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ | Slice accuracy ↑ | Train time (s) |
|---|---|---|---|---|---|---|
| 0 | 0.203 ± 0.003 | 0.953 ± 0.000 | 26.2 ± 4.3 | 3.7 ± 2.1 | 0.938 ± 0.003 | 242 ± 16 |
| 0.1 | 0.205 ± 0.002 | 0.952 ± 0.000 | 12.1 ± 2.8 | 8.5 ± 0.5 | 0.935 ± 0.001 | 346 ± 35 |
| 1 | 0.203 ± 0.001 | 0.953 ± 0.001 | 13.1 ± 2.5 | 5.3 ± 3.1 | 0.935 ± 0.001 | 339 ± 23 |

## Served MAE per target (log1p, test split)

| Method | TotLen Fwd Pkts | TotLen Bwd Pkts | Flow IAT Mean | Flow IAT Std | Pkt Len Mean | Pkt Len Std | Pkt Len Var |
|---|---|---|---|---|---|---|---|
| Global mean | 1.910 | 1.669 | 2.068 | 2.282 | 1.099 | 1.240 | 2.489 |
| Historical mean | 0.266 | 0.176 | 0.366 | 0.484 | 0.116 | 0.144 | 0.288 |
| Persistence | 0.195 | 0.192 | 0.319 | 0.407 | 0.121 | 0.151 | 0.301 |
| Ridge (node features) | 0.644 | 0.802 | 0.316 | 0.408 | 0.384 | 0.370 | 0.760 |
| Random forest (node features) | 0.198 | 0.207 | 0.304 | 0.401 | 0.118 | 0.166 | 0.333 |
| GraphSAGE, no LSTM | 0.172 | 0.166 | 0.249 | 0.353 | 0.104 | 0.129 | 0.259 |
| AHSTGNN (Wang et al. 2023), adapted | 0.149 | 0.155 | 0.232 | 0.337 | 0.097 | 0.117 | 0.231 |
| NetFlow masked graph autoencoder (2026), re-implemented | 0.716 | 0.529 | 0.701 | 0.999 | 0.390 | 0.476 | 0.982 |
| Fused GNN+LSTM (two-stage), lambda=0 | 0.170 | 0.164 | 0.253 | 0.354 | 0.103 | 0.126 | 0.253 |
| Fused GNN+LSTM (two-stage), lambda=0.1 | 0.173 | 0.166 | 0.251 | 0.354 | 0.105 | 0.127 | 0.256 |
| Fused GNN+LSTM (two-stage), lambda=1 | 0.171 | 0.163 | 0.253 | 0.350 | 0.101 | 0.129 | 0.257 |

## LaTeX

```latex
\begin{table}[ht]
\centering
\begin{tabular}{lcccc}
\toprule
Method & Served MAE $\downarrow$ & $R^2$ $\uparrow$ & Zero pred.\ (\%) $\downarrow$ & Inconsistent (\%) $\downarrow$ \\
\midrule
Global mean & 1.822 & -0.000 & 0.0 & 0.0 \\
Historical mean & 0.263 & 0.944 & 26.2 & 0.0 \\
Persistence & 0.241 & 0.944 & 48.6 & 0.0 \\
Ridge (node features) & 0.526 & 0.867 & 17.6 & 2.2 \\
Random forest (node features) & 0.247 $\pm$ 0.001 & 0.948 $\pm$ 0.000 & 14.4 $\pm$ 0.9 & 0.0 $\pm$ 0.0 \\
GraphSAGE, no LSTM & 0.204 $\pm$ 0.002 & 0.952 $\pm$ 0.000 & 19.9 $\pm$ 3.0 & 4.9 $\pm$ 1.4 \\
AHSTGNN (Wang et al. 2023), adapted & 0.188 $\pm$ 0.002 & 0.952 $\pm$ 0.002 & 27.6 $\pm$ 6.5 & 5.6 $\pm$ 2.7 \\
NetFlow masked graph autoencoder (2026), re-implemented & 0.685 $\pm$ 0.021 & 0.791 $\pm$ 0.007 & 10.2 $\pm$ 4.1 & 5.7 $\pm$ 2.0 \\
Fused GNN+LSTM (two-stage), $\lambda$=0 & 0.203 $\pm$ 0.003 & 0.953 $\pm$ 0.000 & 26.2 $\pm$ 4.3 & 3.7 $\pm$ 2.1 \\
Fused GNN+LSTM (two-stage), $\lambda$=0.1 & 0.205 $\pm$ 0.002 & 0.952 $\pm$ 0.000 & 12.1 $\pm$ 2.8 & 8.5 $\pm$ 0.5 \\
Fused GNN+LSTM (two-stage), $\lambda$=1 & 0.203 $\pm$ 0.001 & 0.953 $\pm$ 0.001 & 13.1 $\pm$ 2.5 & 5.3 $\pm$ 3.1 \\
\midrule
Ground truth & 0 & 1 & 19.8 & 0.0 \\
\bottomrule
\end{tabular}
\caption{Test-split comparison on the same windows and nodes (window stride 250); log1p space, after the inference clamp to $\geq 0$. Mean $\pm$ std over seeds.}
\end{table}

\begin{table}[ht]
\centering
\begin{tabular}{lccccc}
\toprule
$\lambda$ & Served MAE $\downarrow$ & $R^2$ $\uparrow$ & Zero pred.\ (\%) $\downarrow$ & Inconsistent (\%) $\downarrow$ & Slice acc.\ $\uparrow$ \\
\midrule
0 & 0.203 $\pm$ 0.003 & 0.953 $\pm$ 0.000 & 26.2 $\pm$ 4.3 & 3.7 $\pm$ 2.1 & 0.938 $\pm$ 0.003 \\
0.1 & 0.205 $\pm$ 0.002 & 0.952 $\pm$ 0.000 & 12.1 $\pm$ 2.8 & 8.5 $\pm$ 0.5 & 0.935 $\pm$ 0.001 \\
1 & 0.203 $\pm$ 0.001 & 0.953 $\pm$ 0.001 & 13.1 $\pm$ 2.5 & 5.3 $\pm$ 3.1 & 0.935 $\pm$ 0.001 \\
\bottomrule
\end{tabular}
\caption{Effect of the moment-consistency weight $\lambda$ (fused GNN+LSTM, two-stage training, test split, window stride 250).}
\end{table}
```
