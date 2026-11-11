## Benchmark 5g-cgad (test split, served predictions, stride 5)

| Method | Runs | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ |
|---|---|---|---|---|---|
| Global mean | 1 | 2.807 | -0.068 | 0.0 | 0.0 |
| Historical mean | 1 | 2.080 | 0.251 | 4.1 | 0.0 |
| Persistence | 1 | 2.641 | -0.149 | 33.3 | 0.0 |
| Ridge (node features) | 1 | 2.572 | 0.045 | 0.0 | 4.0 |
| Random forest (node features) | 3 | 2.254 ± 0.004 | 0.127 ± 0.011 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| GraphSAGE, no LSTM | 3 | 2.141 ± 0.023 | 0.098 ± 0.019 | 1.7 ± 2.1 | 46.8 ± 9.0 |
| AHSTGNN (Wang et al. 2023), adapted | 3 | 2.118 ± 0.036 | 0.095 ± 0.037 | 4.2 ± 4.2 | 42.6 ± 10.2 |
| NetFlow masked graph autoencoder (2026), re-implemented | 3 | 2.358 ± 0.017 | 0.085 ± 0.002 | 7.0 ± 3.4 | 35.7 ± 5.1 |
| Fused GNN+LSTM (two-stage), lambda=0 | 3 | 2.107 ± 0.100 | 0.126 ± 0.040 | 4.8 ± 2.7 | 63.0 ± 1.0 |
| Fused GNN+LSTM (two-stage), lambda=0.1 | 3 | 2.161 ± 0.055 | 0.102 ± 0.018 | 0.2 ± 0.2 | 4.8 ± 3.5 |
| Fused GNN+LSTM (two-stage), lambda=1 | 3 | 2.182 ± 0.067 | 0.098 ± 0.015 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Ground truth (reference) | – | 0 | 1 | 22.5 | 0.0 |

## Consistency weight λ (fused GNN+LSTM, two-stage, test split, stride 5)

| λ | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ | Slice accuracy ↑ | Train time (s) |
|---|---|---|---|---|---|---|
| 0 | 2.107 ± 0.100 | 0.126 ± 0.040 | 4.8 ± 2.7 | 63.0 ± 1.0 | 0.738 ± 0.014 | 106 ± 9 |
| 0.1 | 2.161 ± 0.055 | 0.102 ± 0.018 | 0.2 ± 0.2 | 4.8 ± 3.5 | 0.713 ± 0.003 | 124 ± 4 |
| 1 | 2.182 ± 0.067 | 0.098 ± 0.015 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.726 ± 0.007 | 125 ± 12 |

## Served MAE per target (log1p, test split)

| Method | TotLen Fwd Pkts | TotLen Bwd Pkts | Flow IAT Mean | Flow IAT Std | Pkt Len Mean | Pkt Len Std | Pkt Len Var |
|---|---|---|---|---|---|---|---|
| Global mean | 3.143 | 4.284 | 1.499 | 1.796 | 2.191 | 2.246 | 4.492 |
| Historical mean | 1.973 | 2.662 | 1.393 | 1.642 | 1.360 | 1.843 | 3.684 |
| Persistence | 2.330 | 3.877 | 1.596 | 1.802 | 1.931 | 2.317 | 4.633 |
| Ridge (node features) | 2.962 | 3.974 | 1.425 | 1.662 | 1.748 | 2.077 | 4.153 |
| Random forest (node features) | 2.017 | 3.147 | 1.514 | 1.802 | 1.516 | 1.929 | 3.857 |
| GraphSAGE, no LSTM | 1.888 | 2.980 | 1.463 | 1.760 | 1.434 | 1.818 | 3.642 |
| AHSTGNN (Wang et al. 2023), adapted | 1.920 | 2.891 | 1.415 | 1.690 | 1.450 | 1.816 | 3.644 |
| NetFlow masked graph autoencoder (2026), re-implemented | 2.276 | 3.288 | 1.406 | 1.685 | 1.711 | 2.048 | 4.090 |
| Fused GNN+LSTM (two-stage), lambda=0 | 1.870 | 2.949 | 1.428 | 1.736 | 1.415 | 1.782 | 3.565 |
| Fused GNN+LSTM (two-stage), lambda=0.1 | 1.924 | 3.091 | 1.446 | 1.741 | 1.447 | 1.826 | 3.652 |
| Fused GNN+LSTM (two-stage), lambda=1 | 1.918 | 3.111 | 1.460 | 1.739 | 1.491 | 1.850 | 3.702 |

## LaTeX

```latex
\begin{table}[ht]
\centering
\begin{tabular}{lcccc}
\toprule
Method & Served MAE $\downarrow$ & $R^2$ $\uparrow$ & Zero pred.\ (\%) $\downarrow$ & Inconsistent (\%) $\downarrow$ \\
\midrule
Global mean & 2.807 & -0.068 & 0.0 & 0.0 \\
Historical mean & 2.080 & 0.251 & 4.1 & 0.0 \\
Persistence & 2.641 & -0.149 & 33.3 & 0.0 \\
Ridge (node features) & 2.572 & 0.045 & 0.0 & 4.0 \\
Random forest (node features) & 2.254 $\pm$ 0.004 & 0.127 $\pm$ 0.011 & 0.0 $\pm$ 0.0 & 0.0 $\pm$ 0.0 \\
GraphSAGE, no LSTM & 2.141 $\pm$ 0.023 & 0.098 $\pm$ 0.019 & 1.7 $\pm$ 2.1 & 46.8 $\pm$ 9.0 \\
AHSTGNN (Wang et al. 2023), adapted & 2.118 $\pm$ 0.036 & 0.095 $\pm$ 0.037 & 4.2 $\pm$ 4.2 & 42.6 $\pm$ 10.2 \\
NetFlow masked graph autoencoder (2026), re-implemented & 2.358 $\pm$ 0.017 & 0.085 $\pm$ 0.002 & 7.0 $\pm$ 3.4 & 35.7 $\pm$ 5.1 \\
Fused GNN+LSTM (two-stage), $\lambda$=0 & 2.107 $\pm$ 0.100 & 0.126 $\pm$ 0.040 & 4.8 $\pm$ 2.7 & 63.0 $\pm$ 1.0 \\
Fused GNN+LSTM (two-stage), $\lambda$=0.1 & 2.161 $\pm$ 0.055 & 0.102 $\pm$ 0.018 & 0.2 $\pm$ 0.2 & 4.8 $\pm$ 3.5 \\
Fused GNN+LSTM (two-stage), $\lambda$=1 & 2.182 $\pm$ 0.067 & 0.098 $\pm$ 0.015 & 0.0 $\pm$ 0.0 & 0.0 $\pm$ 0.0 \\
\midrule
Ground truth & 0 & 1 & 22.5 & 0.0 \\
\bottomrule
\end{tabular}
\caption{Test-split comparison on the same windows and nodes (window stride 5); log1p space, after the inference clamp to $\geq 0$. Mean $\pm$ std over seeds.}
\end{table}

\begin{table}[ht]
\centering
\begin{tabular}{lccccc}
\toprule
$\lambda$ & Served MAE $\downarrow$ & $R^2$ $\uparrow$ & Zero pred.\ (\%) $\downarrow$ & Inconsistent (\%) $\downarrow$ & Slice acc.\ $\uparrow$ \\
\midrule
0 & 2.107 $\pm$ 0.100 & 0.126 $\pm$ 0.040 & 4.8 $\pm$ 2.7 & 63.0 $\pm$ 1.0 & 0.738 $\pm$ 0.014 \\
0.1 & 2.161 $\pm$ 0.055 & 0.102 $\pm$ 0.018 & 0.2 $\pm$ 0.2 & 4.8 $\pm$ 3.5 & 0.713 $\pm$ 0.003 \\
1 & 2.182 $\pm$ 0.067 & 0.098 $\pm$ 0.015 & 0.0 $\pm$ 0.0 & 0.0 $\pm$ 0.0 & 0.726 $\pm$ 0.007 \\
\bottomrule
\end{tabular}
\caption{Effect of the moment-consistency weight $\lambda$ (fused GNN+LSTM, two-stage training, test split, window stride 5).}
\end{table}
```
