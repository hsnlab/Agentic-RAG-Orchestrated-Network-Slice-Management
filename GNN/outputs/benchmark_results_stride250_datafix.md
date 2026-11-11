## Benchmark (test split, served predictions, stride 250)

| Method | Runs | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ |
|---|---|---|---|---|---|
| Global mean | 1 | 1.822 | -0.000 | 0.0 | 0.0 |
| Historical mean | 1 | 0.263 | 0.944 | 26.2 | 0.0 |
| Persistence | 1 | 0.241 | 0.944 | 48.6 | 0.0 |
| Ridge (node features) | 1 | 0.526 | 0.867 | 17.6 | 2.2 |
| Random forest (node features) | 3 | 0.247 ± 0.001 | 0.948 ± 0.000 | 14.4 ± 0.9 | 0.0 ± 0.0 |
| GraphSAGE, no LSTM | 3 | 0.201 ± 0.003 | 0.952 ± 0.000 | 29.1 ± 1.8 | 8.4 ± 2.9 |
| Fused GNN+LSTM (two-stage), lambda=0 | 3 | 0.202 ± 0.002 | 0.952 ± 0.000 | 21.0 ± 1.7 | 4.5 ± 1.1 |
| Fused GNN+LSTM (two-stage), lambda=0.03 | 3 | 0.203 ± 0.002 | 0.952 ± 0.000 | 26.5 ± 6.8 | 4.4 ± 2.0 |
| Fused GNN+LSTM (two-stage), lambda=0.1 | 3 | 0.203 ± 0.003 | 0.952 ± 0.000 | 16.0 ± 7.0 | 5.7 ± 2.8 |
| Fused GNN+LSTM (two-stage), lambda=0.3 | 3 | 0.203 ± 0.001 | 0.953 ± 0.000 | 14.6 ± 5.8 | 7.1 ± 1.8 |
| Fused GNN+LSTM (two-stage), lambda=1 | 3 | 0.206 ± 0.002 | 0.952 ± 0.000 | 12.7 ± 1.9 | 7.9 ± 2.9 |
| Fused GNN+LSTM (two-stage), lambda=3 | 3 | 0.201 ± 0.002 | 0.953 ± 0.001 | 11.4 ± 7.9 | 4.5 ± 3.6 |
| Ground truth (reference) | – | 0 | 1 | 19.8 | 0.0 |

## Consistency weight λ (fused GNN+LSTM, two-stage, test split, stride 250)

| λ | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ | Slice accuracy ↑ | Train time (s) |
|---|---|---|---|---|---|---|
| 0 | 0.202 ± 0.002 | 0.952 ± 0.000 | 21.0 ± 1.7 | 4.5 ± 1.1 | 0.936 ± 0.002 | 277 ± 24 |
| 0.03 | 0.203 ± 0.002 | 0.952 ± 0.000 | 26.5 ± 6.8 | 4.4 ± 2.0 | 0.934 ± 0.002 | 375 ± 59 |
| 0.1 | 0.203 ± 0.003 | 0.952 ± 0.000 | 16.0 ± 7.0 | 5.7 ± 2.8 | 0.935 ± 0.002 | 275 ± 47 |
| 0.3 | 0.203 ± 0.001 | 0.953 ± 0.000 | 14.6 ± 5.8 | 7.1 ± 1.8 | 0.937 ± 0.002 | 329 ± 12 |
| 1 | 0.206 ± 0.002 | 0.952 ± 0.000 | 12.7 ± 1.9 | 7.9 ± 2.9 | 0.936 ± 0.001 | 311 ± 16 |
| 3 | 0.201 ± 0.002 | 0.953 ± 0.001 | 11.4 ± 7.9 | 4.5 ± 3.6 | 0.938 ± 0.001 | 303 ± 24 |

## Served MAE per target (log1p, test split)

| Method | TotLen Fwd Pkts | TotLen Bwd Pkts | Flow IAT Mean | Flow IAT Std | Pkt Len Mean | Pkt Len Std | Pkt Len Var |
|---|---|---|---|---|---|---|---|
| Global mean | 1.910 | 1.669 | 2.068 | 2.282 | 1.099 | 1.240 | 2.489 |
| Historical mean | 0.266 | 0.176 | 0.366 | 0.484 | 0.116 | 0.144 | 0.288 |
| Persistence | 0.195 | 0.192 | 0.319 | 0.407 | 0.121 | 0.151 | 0.301 |
| Ridge (node features) | 0.644 | 0.802 | 0.316 | 0.408 | 0.384 | 0.370 | 0.760 |
| Random forest (node features) | 0.198 | 0.207 | 0.304 | 0.401 | 0.118 | 0.166 | 0.333 |
| GraphSAGE, no LSTM | 0.170 | 0.161 | 0.249 | 0.353 | 0.102 | 0.125 | 0.250 |
| Fused GNN+LSTM (two-stage), lambda=0 | 0.169 | 0.161 | 0.246 | 0.355 | 0.102 | 0.128 | 0.256 |
| Fused GNN+LSTM (two-stage), lambda=0.03 | 0.173 | 0.164 | 0.249 | 0.351 | 0.103 | 0.126 | 0.252 |
| Fused GNN+LSTM (two-stage), lambda=0.1 | 0.174 | 0.163 | 0.253 | 0.350 | 0.103 | 0.126 | 0.253 |
| Fused GNN+LSTM (two-stage), lambda=0.3 | 0.168 | 0.162 | 0.249 | 0.356 | 0.102 | 0.126 | 0.254 |
| Fused GNN+LSTM (two-stage), lambda=1 | 0.175 | 0.165 | 0.255 | 0.354 | 0.105 | 0.129 | 0.259 |
| Fused GNN+LSTM (two-stage), lambda=3 | 0.170 | 0.163 | 0.248 | 0.346 | 0.103 | 0.126 | 0.253 |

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
GraphSAGE, no LSTM & 0.201 $\pm$ 0.003 & 0.952 $\pm$ 0.000 & 29.1 $\pm$ 1.8 & 8.4 $\pm$ 2.9 \\
Fused GNN+LSTM (two-stage), $\lambda$=0 & 0.202 $\pm$ 0.002 & 0.952 $\pm$ 0.000 & 21.0 $\pm$ 1.7 & 4.5 $\pm$ 1.1 \\
Fused GNN+LSTM (two-stage), $\lambda$=0.03 & 0.203 $\pm$ 0.002 & 0.952 $\pm$ 0.000 & 26.5 $\pm$ 6.8 & 4.4 $\pm$ 2.0 \\
Fused GNN+LSTM (two-stage), $\lambda$=0.1 & 0.203 $\pm$ 0.003 & 0.952 $\pm$ 0.000 & 16.0 $\pm$ 7.0 & 5.7 $\pm$ 2.8 \\
Fused GNN+LSTM (two-stage), $\lambda$=0.3 & 0.203 $\pm$ 0.001 & 0.953 $\pm$ 0.000 & 14.6 $\pm$ 5.8 & 7.1 $\pm$ 1.8 \\
Fused GNN+LSTM (two-stage), $\lambda$=1 & 0.206 $\pm$ 0.002 & 0.952 $\pm$ 0.000 & 12.7 $\pm$ 1.9 & 7.9 $\pm$ 2.9 \\
Fused GNN+LSTM (two-stage), $\lambda$=3 & 0.201 $\pm$ 0.002 & 0.953 $\pm$ 0.001 & 11.4 $\pm$ 7.9 & 4.5 $\pm$ 3.6 \\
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
0 & 0.202 $\pm$ 0.002 & 0.952 $\pm$ 0.000 & 21.0 $\pm$ 1.7 & 4.5 $\pm$ 1.1 & 0.936 $\pm$ 0.002 \\
0.03 & 0.203 $\pm$ 0.002 & 0.952 $\pm$ 0.000 & 26.5 $\pm$ 6.8 & 4.4 $\pm$ 2.0 & 0.934 $\pm$ 0.002 \\
0.1 & 0.203 $\pm$ 0.003 & 0.952 $\pm$ 0.000 & 16.0 $\pm$ 7.0 & 5.7 $\pm$ 2.8 & 0.935 $\pm$ 0.002 \\
0.3 & 0.203 $\pm$ 0.001 & 0.953 $\pm$ 0.000 & 14.6 $\pm$ 5.8 & 7.1 $\pm$ 1.8 & 0.937 $\pm$ 0.002 \\
1 & 0.206 $\pm$ 0.002 & 0.952 $\pm$ 0.000 & 12.7 $\pm$ 1.9 & 7.9 $\pm$ 2.9 & 0.936 $\pm$ 0.001 \\
3 & 0.201 $\pm$ 0.002 & 0.953 $\pm$ 0.001 & 11.4 $\pm$ 7.9 & 4.5 $\pm$ 3.6 & 0.938 $\pm$ 0.001 \\
\bottomrule
\end{tabular}
\caption{Effect of the moment-consistency weight $\lambda$ (fused GNN+LSTM, two-stage training, test split, window stride 250).}
\end{table}
```
