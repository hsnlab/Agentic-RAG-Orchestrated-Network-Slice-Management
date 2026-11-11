## Benchmark 5g-nidd (test split, served predictions, stride 5)

| Method | Runs | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ |
|---|---|---|---|---|---|
| Global mean | 1 | 2.966 | -0.010 | 0.0 | 0.0 |
| Historical mean | 1 | 2.431 | 0.007 | 41.9 | 0.0 |
| Persistence | 1 | 1.337 | 0.545 | 56.6 | 0.0 |
| Ridge (node features) | 1 | 1.631 | 0.459 | 20.8 | 10.9 |
| Random forest (node features) | 3 | 1.232 ± 0.005 | 0.602 ± 0.003 | 24.3 ± 0.5 | 0.0 ± 0.0 |
| GraphSAGE, no LSTM | 3 | 1.302 ± 0.016 | 0.518 ± 0.007 | 30.0 ± 3.6 | 17.1 ± 5.7 |
| AHSTGNN (Wang et al. 2023), adapted | 3 | 1.291 ± 0.060 | 0.512 ± 0.034 | 18.9 ± 13.6 | 39.5 ± 26.1 |
| NetFlow masked graph autoencoder (2026), re-implemented | 3 | 1.337 ± 0.015 | 0.564 ± 0.005 | 28.2 ± 2.2 | 28.2 ± 1.2 |
| Fused GNN+LSTM (two-stage), lambda=0 | 3 | 1.291 ± 0.023 | 0.525 ± 0.009 | 29.1 ± 12.0 | 11.8 ± 5.0 |
| Fused GNN+LSTM (two-stage), lambda=0.1 | 3 | 1.304 ± 0.009 | 0.521 ± 0.008 | 14.0 ± 8.5 | 34.3 ± 5.9 |
| Fused GNN+LSTM (two-stage), lambda=1 | 3 | 1.314 ± 0.017 | 0.521 ± 0.012 | 6.2 ± 1.3 | 8.9 ± 5.7 |
| Ground truth (reference) | – | 0 | 1 | 26.9 | 0.0 |

## Consistency weight λ (fused GNN+LSTM, two-stage, test split, stride 5)

| λ | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ | Slice accuracy ↑ | Train time (s) |
|---|---|---|---|---|---|---|
| 0 | 1.291 ± 0.023 | 0.525 ± 0.009 | 29.1 ± 12.0 | 11.8 ± 5.0 | 0.740 ± 0.012 | 564 ± 51 |
| 0.1 | 1.304 ± 0.009 | 0.521 ± 0.008 | 14.0 ± 8.5 | 34.3 ± 5.9 | 0.738 ± 0.004 | 641 ± 56 |
| 1 | 1.314 ± 0.017 | 0.521 ± 0.012 | 6.2 ± 1.3 | 8.9 ± 5.7 | 0.749 ± 0.002 | 718 ± 62 |

## Served MAE per target (log1p, test split)

| Method | TotLen Fwd Pkts | TotLen Bwd Pkts | Flow IAT Mean | Flow IAT Std | Pkt Len Mean | Pkt Len Std | Pkt Len Var |
|---|---|---|---|---|---|---|---|
| Global mean | 3.190 | 3.888 | 1.997 | 1.945 | 2.222 | 2.500 | 5.018 |
| Historical mean | 2.679 | 3.155 | 1.721 | 1.849 | 1.895 | 1.911 | 3.807 |
| Persistence | 1.242 | 1.518 | 1.564 | 1.627 | 0.947 | 0.826 | 1.639 |
| Ridge (node features) | 1.412 | 1.878 | 1.782 | 1.910 | 1.105 | 1.110 | 2.218 |
| Random forest (node features) | 1.107 | 1.401 | 1.411 | 1.608 | 0.849 | 0.754 | 1.492 |
| GraphSAGE, no LSTM | 1.183 | 1.473 | 1.514 | 1.661 | 0.869 | 0.809 | 1.605 |
| AHSTGNN (Wang et al. 2023), adapted | 1.199 | 1.411 | 1.556 | 1.756 | 0.872 | 0.753 | 1.491 |
| NetFlow masked graph autoencoder (2026), re-implemented | 1.197 | 1.489 | 1.486 | 1.770 | 0.925 | 0.840 | 1.654 |
| Fused GNN+LSTM (two-stage), lambda=0 | 1.185 | 1.452 | 1.512 | 1.661 | 0.865 | 0.793 | 1.571 |
| Fused GNN+LSTM (two-stage), lambda=0.1 | 1.215 | 1.469 | 1.499 | 1.654 | 0.881 | 0.806 | 1.603 |
| Fused GNN+LSTM (two-stage), lambda=1 | 1.227 | 1.479 | 1.490 | 1.652 | 0.894 | 0.826 | 1.634 |

## LaTeX

```latex
\begin{table}[ht]
\centering
\begin{tabular}{lcccc}
\toprule
Method & Served MAE $\downarrow$ & $R^2$ $\uparrow$ & Zero pred.\ (\%) $\downarrow$ & Inconsistent (\%) $\downarrow$ \\
\midrule
Global mean & 2.966 & -0.010 & 0.0 & 0.0 \\
Historical mean & 2.431 & 0.007 & 41.9 & 0.0 \\
Persistence & 1.337 & 0.545 & 56.6 & 0.0 \\
Ridge (node features) & 1.631 & 0.459 & 20.8 & 10.9 \\
Random forest (node features) & 1.232 $\pm$ 0.005 & 0.602 $\pm$ 0.003 & 24.3 $\pm$ 0.5 & 0.0 $\pm$ 0.0 \\
GraphSAGE, no LSTM & 1.302 $\pm$ 0.016 & 0.518 $\pm$ 0.007 & 30.0 $\pm$ 3.6 & 17.1 $\pm$ 5.7 \\
AHSTGNN (Wang et al. 2023), adapted & 1.291 $\pm$ 0.060 & 0.512 $\pm$ 0.034 & 18.9 $\pm$ 13.6 & 39.5 $\pm$ 26.1 \\
NetFlow masked graph autoencoder (2026), re-implemented & 1.337 $\pm$ 0.015 & 0.564 $\pm$ 0.005 & 28.2 $\pm$ 2.2 & 28.2 $\pm$ 1.2 \\
Fused GNN+LSTM (two-stage), $\lambda$=0 & 1.291 $\pm$ 0.023 & 0.525 $\pm$ 0.009 & 29.1 $\pm$ 12.0 & 11.8 $\pm$ 5.0 \\
Fused GNN+LSTM (two-stage), $\lambda$=0.1 & 1.304 $\pm$ 0.009 & 0.521 $\pm$ 0.008 & 14.0 $\pm$ 8.5 & 34.3 $\pm$ 5.9 \\
Fused GNN+LSTM (two-stage), $\lambda$=1 & 1.314 $\pm$ 0.017 & 0.521 $\pm$ 0.012 & 6.2 $\pm$ 1.3 & 8.9 $\pm$ 5.7 \\
\midrule
Ground truth & 0 & 1 & 26.9 & 0.0 \\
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
0 & 1.291 $\pm$ 0.023 & 0.525 $\pm$ 0.009 & 29.1 $\pm$ 12.0 & 11.8 $\pm$ 5.0 & 0.740 $\pm$ 0.012 \\
0.1 & 1.304 $\pm$ 0.009 & 0.521 $\pm$ 0.008 & 14.0 $\pm$ 8.5 & 34.3 $\pm$ 5.9 & 0.738 $\pm$ 0.004 \\
1 & 1.314 $\pm$ 0.017 & 0.521 $\pm$ 0.012 & 6.2 $\pm$ 1.3 & 8.9 $\pm$ 5.7 & 0.749 $\pm$ 0.002 \\
\bottomrule
\end{tabular}
\caption{Effect of the moment-consistency weight $\lambda$ (fused GNN+LSTM, two-stage training, test split, window stride 5).}
\end{table}
```
