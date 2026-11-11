## Benchmark variot (test split, served predictions, stride 250)

| Method | Runs | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ |
|---|---|---|---|---|---|
| AHSTGNN (Wang et al. 2023), adapted | 3 | 0.188 ± 0.002 | 0.953 ± 0.001 | 22.7 ± 6.5 | 6.6 ± 6.1 |
| NetFlow masked graph autoencoder (2026), re-implemented | 3 | 0.684 ± 0.030 | 0.787 ± 0.017 | 11.9 ± 5.3 | 12.1 ± 5.3 |
| Ground truth (reference) | – | 0 | 1 | 19.8 | 0.0 |

## Consistency weight λ (fused GNN+LSTM, two-stage, test split, stride 250)

| λ | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ | Slice accuracy ↑ | Train time (s) |
|---|---|---|---|---|---|---|

## Served MAE per target (log1p, test split)

| Method | TotLen Fwd Pkts | TotLen Bwd Pkts | Flow IAT Mean | Flow IAT Std | Pkt Len Mean | Pkt Len Std | Pkt Len Var |
|---|---|---|---|---|---|---|---|
| AHSTGNN (Wang et al. 2023), adapted | 0.156 | 0.155 | 0.232 | 0.330 | 0.095 | 0.117 | 0.234 |
| NetFlow masked graph autoencoder (2026), re-implemented | 0.726 | 0.526 | 0.720 | 1.018 | 0.392 | 0.458 | 0.951 |

## LaTeX

```latex
\begin{table}[ht]
\centering
\begin{tabular}{lcccc}
\toprule
Method & Served MAE $\downarrow$ & $R^2$ $\uparrow$ & Zero pred.\ (\%) $\downarrow$ & Inconsistent (\%) $\downarrow$ \\
\midrule
AHSTGNN (Wang et al. 2023), adapted & 0.188 $\pm$ 0.002 & 0.953 $\pm$ 0.001 & 22.7 $\pm$ 6.5 & 6.6 $\pm$ 6.1 \\
NetFlow masked graph autoencoder (2026), re-implemented & 0.684 $\pm$ 0.030 & 0.787 $\pm$ 0.017 & 11.9 $\pm$ 5.3 & 12.1 $\pm$ 5.3 \\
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
\bottomrule
\end{tabular}
\caption{Effect of the moment-consistency weight $\lambda$ (fused GNN+LSTM, two-stage training, test split, window stride 250).}
\end{table}
```
