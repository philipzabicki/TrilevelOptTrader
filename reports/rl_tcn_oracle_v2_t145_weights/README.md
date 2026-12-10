# rl_tcn_oracle_v2 winner t145: weights for review

Trial **t145** (cfg `1a3a5b95584bd6f8`) of study `rl_tcn_oracle_v2`: the leader by the study rule
(`best objective 0.5 mean(9) + 0.5 mean(3 lowest) among COMPLETE trials (ties -> earlier); no admissible trial -> no winner`), objective -7,226.66 USDC. **No trial beat FLAT**; this is the
least-losing configuration, not a working strategy. One configuration, three independently trained models (seeds
37/38/39); they are not an ensemble, each was replayed on its own.

## What the model does
Input at decision minute `t` (feature timestamp, UTC): the model input `z` of the **42 minutes
t−41 … t** (current minute last) × **354 features2 columns** in the order of `feature_order.csv`.
`z = float32((x − mean) / scale)`, non-finite `x` replaced by the training median first (scaler
`train_before_july.json`, same file as the feature audit). Output: 3 logits **FLAT, LONG, SHORT**; the replay
takes the argmax as the target position (FLAT 0, LONG +1, SHORT −1). Training target: soft labels of Oracle `t68`,
early stopping on July soft CE.

```
h = z @ proj.weight.T + proj.bias                # (window, 96): same projection for every minute
for block i:                                     # causal residual block, zero left padding inside the window
    y[t, c] = dw.bias[c] + Σ_k dw.weight[c, k] · h[t − lag_k, c]     # depthwise: each channel only with itself
    y = y @ pw.weight.T + pw.bias                # pointwise: mixes channels (out_channel × in_channel)
    h = h + relu(y)                            # dropout 0.226 only in training
r = h[last minute]                               # (96,)
u = silu(r @ head0.weight.T + head0.bias)       # (90,), dropout 0.138 only in training
logits = u @ head_out.weight.T + head_out.bias   # (3,) FLAT, LONG, SHORT
```
A position earlier than the window start counts as zero in every block. Receptive field 45
minutes > window 42: the last 3 lags reach only padding.

| block | kernel | dilation | span (min) | taps |
|---|---|---|---|---|
| 0 | 5 | 1 | 4 | `block0_dw_weight.csv` columns `lag4` … `lag0` |
| 1 | 8 | 1 | 7 | `block1_dw_weight.csv` columns `lag7` … `lag0` |
| 2 | 13 | 2 | 24 | `block2_dw_weight.csv` columns `lag24` … `lag0` |
| 3 | 4 | 3 | 9 | `block3_dw_weight.csv` columns `lag9` … `lag0` |

## Files (per seed folder `s37/`, `s38/`, `s39/`)
| file | shape | rows × columns |
|---|---|---|
| `proj_weight.csv` | 96 × 354 | channel `c00…c95` × feature name |
| `blockN_dw_weight.csv` | 96 × kernel | channel × `lagL` = weight on the minute L minutes before (lag0 = same minute) |
| `blockN_pw_weight.csv` | 96 × 96 | out_channel × in_channel |
| `channel_biases.csv` | 96 rows | proj bias and dw / pw biases of every block, per channel |
| `head0_weight.csv`, `head0_bias.csv` | 90 × 96 | hidden unit `h00…` × channel |
| `head_out_weight.csv`, `head_out_bias.csv` | 3 × 90 | class FLAT / LONG / SHORT × hidden unit |
| `input_weight_norms.csv` | 354 rows | L2 and max \|w\| of each feature's projection column, sorted. Descriptive only: not an importance measure (later layers and correlated inputs decide the effect) |
| `weights.npz` | all tensors | lossless float32, original PyTorch names and shapes (`blocks.i.dw.weight` is `(d, 1, K)`, `pw` `(d, d, 1)`) |

CSV values are the shortest decimal text that reads back to the same float32. Channels have no meaning of their own;
they are only indices shared across files (channel `cNN` of `proj` feeds `cNN` of block 0, and so on).

Top level: `manifest.json` (params, hashes, training and replay results per seed, check results),
`feature_order.csv` (input order with family, generator and scaler median / mean / scale).

## Seeds
| seed | best epoch / run | July CE 50/50 | PnL Aug | PnL Sep | PnL Oct | forward check |
|---|---|---|---|---|---|---|
| 37 | 1 / 4 | 0.917957 | -6,033 | -5,975 | -8,226 | 1206 rows, max Δlogit 1.9e-06, sides equal |
| 38 | 1 / 4 | 0.989844 | -5,869 | -6,187 | -7,229 | 1205 rows, max Δlogit 2.3e-06, sides equal |
| 39 | 1 / 4 | 0.936941 | -6,092 | -6,278 | -7,931 | 1206 rows, max Δlogit 3.1e-06, sides equal |

The check runs the NumPy forward pass above on the exported tensors for 400+2 rows of every replay
month, with the window rebuilt from features2 and the scaler, against the logits stored in `prediction.parquet`
(tolerance 0.001 fixed in advance; argmax side must be equal).

Source: checkpoints under `D:\Cloud\filips19\github\TrilevelOptTrader-mlp6\data\rl\runs\tcn_oracle_v2` (worktree TrilevelOptTrader-mlp6, read only). Regenerate:
`$env:PYTHONPATH = "src"; .venv-rl\Scripts\python.exe -m trilevel_v1.rl.weights_export`.
Feature meanings and statistics: `reports/rl_feature_audit_v1_agent/`.
