## Benchmark (test split, served predictions, stride 250)

| Method | Runs | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ |
|---|---|---|---|---|---|
| Global mean | 1 | 1.831 | -0.000 | 0.0 | 0.0 |
| Historical mean | 1 | 0.261 | 0.941 | 18.4 | 0.0 |
| Persistence | 1 | 0.241 | 0.937 | 49.1 | 0.0 |
| Ridge (node features) | 1 | 0.501 | 0.865 | 17.6 | 5.7 |
| Random forest (node features) | 3 | 0.315 ± 0.001 | 0.929 ± 0.001 | 9.0 ± 0.2 | 0.0 ± 0.0 |
| GraphSAGE, no LSTM | 3 | 0.215 ± 0.006 | 0.946 ± 0.001 | 24.1 ± 6.5 | 4.5 ± 3.9 |
| Fused GNN+LSTM (two-stage), lambda=0 | 3 | 0.213 ± 0.002 | 0.946 ± 0.000 | 20.3 ± 2.7 | 10.5 ± 3.4 |
| Fused GNN+LSTM (two-stage), lambda=0.03 | 3 | 0.214 ± 0.004 | 0.947 ± 0.000 | 14.0 ± 2.0 | 6.4 ± 6.0 |
| Fused GNN+LSTM (two-stage), lambda=0.1 | 3 | 0.213 ± 0.002 | 0.946 ± 0.001 | 20.2 ± 4.7 | 6.4 ± 3.0 |
| Fused GNN+LSTM (two-stage), lambda=0.3 | 3 | 0.214 ± 0.002 | 0.946 ± 0.001 | 16.5 ± 2.9 | 8.3 ± 4.9 |
| Fused GNN+LSTM (two-stage), lambda=1 | 3 | 0.209 ± 0.000 | 0.946 ± 0.000 | 12.1 ± 6.2 | 8.0 ± 3.5 |
| Fused GNN+LSTM (two-stage), lambda=3 | 3 | 0.215 ± 0.004 | 0.946 ± 0.000 | 7.7 ± 4.1 | 6.1 ± 3.4 |
| Ground truth (reference) | – | 0 | 1 | 16.5 | 0.0 |

## Consistency weight λ (fused GNN+LSTM, two-stage, test split, stride 250)

| λ | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ | Slice accuracy ↑ | Train time (s) |
|---|---|---|---|---|---|---|
| 0 | 0.213 ± 0.002 | 0.946 ± 0.000 | 20.3 ± 2.7 | 10.5 ± 3.4 | 0.936 ± 0.004 | 170 ± 12 |
| 0.03 | 0.214 ± 0.004 | 0.947 ± 0.000 | 14.0 ± 2.0 | 6.4 ± 6.0 | 0.938 ± 0.004 | 194 ± 7 |
| 0.1 | 0.213 ± 0.002 | 0.946 ± 0.001 | 20.2 ± 4.7 | 6.4 ± 3.0 | 0.935 ± 0.001 | 193 ± 28 |
| 0.3 | 0.214 ± 0.002 | 0.946 ± 0.001 | 16.5 ± 2.9 | 8.3 ± 4.9 | 0.932 ± 0.005 | 199 ± 19 |
| 1 | 0.209 ± 0.000 | 0.946 ± 0.000 | 12.1 ± 6.2 | 8.0 ± 3.5 | 0.940 ± 0.002 | 213 ± 15 |
| 3 | 0.215 ± 0.004 | 0.946 ± 0.000 | 7.7 ± 4.1 | 6.1 ± 3.4 | 0.934 ± 0.002 | 227 ± 20 |

## Served MAE per target (log1p, test split)

| Method | TotLen Fwd Pkts | TotLen Bwd Pkts | Flow IAT Mean | Flow IAT Std | Pkt Len Mean | Pkt Len Std | Pkt Len Var |
|---|---|---|---|---|---|---|---|
| Global mean | 1.901 | 1.663 | 2.102 | 2.360 | 1.101 | 1.227 | 2.463 |
| Historical mean | 0.267 | 0.176 | 0.358 | 0.477 | 0.117 | 0.143 | 0.286 |
| Persistence | 0.197 | 0.196 | 0.319 | 0.419 | 0.116 | 0.146 | 0.292 |
| Ridge (node features) | 0.626 | 0.691 | 0.317 | 0.420 | 0.358 | 0.356 | 0.739 |
| Random forest (node features) | 0.225 | 0.231 | 0.455 | 0.554 | 0.138 | 0.202 | 0.403 |
| GraphSAGE, no LSTM | 0.179 | 0.177 | 0.274 | 0.369 | 0.105 | 0.133 | 0.267 |
| Fused GNN+LSTM (two-stage), lambda=0 | 0.177 | 0.178 | 0.272 | 0.376 | 0.106 | 0.128 | 0.257 |
| Fused GNN+LSTM (two-stage), lambda=0.03 | 0.180 | 0.176 | 0.270 | 0.371 | 0.106 | 0.131 | 0.264 |
| Fused GNN+LSTM (two-stage), lambda=0.1 | 0.178 | 0.178 | 0.270 | 0.376 | 0.106 | 0.127 | 0.255 |
| Fused GNN+LSTM (two-stage), lambda=0.3 | 0.179 | 0.176 | 0.272 | 0.377 | 0.105 | 0.129 | 0.259 |
| Fused GNN+LSTM (two-stage), lambda=1 | 0.175 | 0.178 | 0.262 | 0.364 | 0.105 | 0.126 | 0.255 |
| Fused GNN+LSTM (two-stage), lambda=3 | 0.181 | 0.184 | 0.268 | 0.369 | 0.104 | 0.134 | 0.267 |

## LaTeX

```latex
\begin{table}[ht]
\centering
\begin{tabular}{lcccc}
\toprule
Method & Served MAE $\downarrow$ & $R^2$ $\uparrow$ & Zero pred.\ (\%) $\downarrow$ & Inconsistent (\%) $\downarrow$ \\
\midrule
Global mean & 1.831 & -0.000 & 0.0 & 0.0 \\
Historical mean & 0.261 & 0.941 & 18.4 & 0.0 \\
Persistence & 0.241 & 0.937 & 49.1 & 0.0 \\
Ridge (node features) & 0.501 & 0.865 & 17.6 & 5.7 \\
Random forest (node features) & 0.315 $\pm$ 0.001 & 0.929 $\pm$ 0.001 & 9.0 $\pm$ 0.2 & 0.0 $\pm$ 0.0 \\
GraphSAGE, no LSTM & 0.215 $\pm$ 0.006 & 0.946 $\pm$ 0.001 & 24.1 $\pm$ 6.5 & 4.5 $\pm$ 3.9 \\
Fused GNN+LSTM (two-stage), $\lambda$=0 & 0.213 $\pm$ 0.002 & 0.946 $\pm$ 0.000 & 20.3 $\pm$ 2.7 & 10.5 $\pm$ 3.4 \\
Fused GNN+LSTM (two-stage), $\lambda$=0.03 & 0.214 $\pm$ 0.004 & 0.947 $\pm$ 0.000 & 14.0 $\pm$ 2.0 & 6.4 $\pm$ 6.0 \\
Fused GNN+LSTM (two-stage), $\lambda$=0.1 & 0.213 $\pm$ 0.002 & 0.946 $\pm$ 0.001 & 20.2 $\pm$ 4.7 & 6.4 $\pm$ 3.0 \\
Fused GNN+LSTM (two-stage), $\lambda$=0.3 & 0.214 $\pm$ 0.002 & 0.946 $\pm$ 0.001 & 16.5 $\pm$ 2.9 & 8.3 $\pm$ 4.9 \\
Fused GNN+LSTM (two-stage), $\lambda$=1 & 0.209 $\pm$ 0.000 & 0.946 $\pm$ 0.000 & 12.1 $\pm$ 6.2 & 8.0 $\pm$ 3.5 \\
Fused GNN+LSTM (two-stage), $\lambda$=3 & 0.215 $\pm$ 0.004 & 0.946 $\pm$ 0.000 & 7.7 $\pm$ 4.1 & 6.1 $\pm$ 3.4 \\
\midrule
Ground truth & 0 & 1 & 16.5 & 0.0 \\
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
0 & 0.213 $\pm$ 0.002 & 0.946 $\pm$ 0.000 & 20.3 $\pm$ 2.7 & 10.5 $\pm$ 3.4 & 0.936 $\pm$ 0.004 \\
0.03 & 0.214 $\pm$ 0.004 & 0.947 $\pm$ 0.000 & 14.0 $\pm$ 2.0 & 6.4 $\pm$ 6.0 & 0.938 $\pm$ 0.004 \\
0.1 & 0.213 $\pm$ 0.002 & 0.946 $\pm$ 0.001 & 20.2 $\pm$ 4.7 & 6.4 $\pm$ 3.0 & 0.935 $\pm$ 0.001 \\
0.3 & 0.214 $\pm$ 0.002 & 0.946 $\pm$ 0.001 & 16.5 $\pm$ 2.9 & 8.3 $\pm$ 4.9 & 0.932 $\pm$ 0.005 \\
1 & 0.209 $\pm$ 0.000 & 0.946 $\pm$ 0.000 & 12.1 $\pm$ 6.2 & 8.0 $\pm$ 3.5 & 0.940 $\pm$ 0.002 \\
3 & 0.215 $\pm$ 0.004 & 0.946 $\pm$ 0.000 & 7.7 $\pm$ 4.1 & 6.1 $\pm$ 3.4 & 0.934 $\pm$ 0.002 \\
\bottomrule
\end{tabular}
\caption{Effect of the moment-consistency weight $\lambda$ (fused GNN+LSTM, two-stage training, test split, window stride 250).}
\end{table}
```
