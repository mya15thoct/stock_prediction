# MST-Net: Multi-Scale Transformer for Stock Price Forecasting

Code for **MST-Net**, a hybrid Transformer and multi-scale CNN for next-day closing-price forecasting on the Vietnamese stock market.

> Published at **ICTA** · First author: Tran Thi Kim Ngan · [DOI: 10.1007/978-3-032-18316-3_23](https://doi.org/10.1007/978-3-032-18316-3_23)

## Model

```
OHLCV window (48 days)
   │
   ├─> Time2Vector (learned linear + periodic sinusoidal encoding)
   │
   ├─> Multi-scale 1-D CNN: kernels 3 / 5 / 7  ── short, medium and longer local patterns
   │
   └─> concat ─> 2 × Transformer encoder ─> max + average pooling ─> residual MLP ─> next close
```

- **Time2Vector** gives the Transformer a learnable sense of time from the price series itself.
- **Multi-scale convolutions** capture local patterns at three window sizes before attention models longer dependencies.
- **Loss:** 0.8 × Huber + 0.2 × MAE, robust to price spikes.
- **Metrics:** MSE, RMSE, MAE, MAPE, R².

## Data

Daily OHLCV for nine VN30/HOSE tickers from 2020 to 2025: **DPM, HPG, KDC, PLX, TCB, VCB, VHM, VIC, VNM**, collected from CafeF with [`trainingset/cafef_stock.py`](trainingset/cafef_stock.py).

## Baselines and ablations

| File | Model |
|---|---|
| [`mst_net/mst_net.py`](mst_net/mst_net.py) | **MST-Net** (full model) |
| [`mst_net/baseline.py`](mst_net/baseline.py) | Transformer baseline |
| [`mst_net/transformer_cnn.py`](mst_net/transformer_cnn.py), [`mst_net/trans_time2vector.py`](mst_net/trans_time2vector.py) | Ablations: without Time2Vector / without multi-scale CNN |
| [`model_compare/`](model_compare/) | GRU, Transformer, CNN-Transformer, Transformer + Time2Vector |

## Run

```bash
pip install -r requirements.txt

# Train and evaluate on one ticker
python mst_net/mst_net.py --ticker VCB --mode train_and_test

# All tickers, using saved models
python mst_net/mst_net.py --mode test
```

## Citation

If you use this code, please cite the ICTA paper via its [DOI](https://doi.org/10.1007/978-3-032-18316-3_23).
