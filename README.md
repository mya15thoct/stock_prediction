# MST-Net: Multi-Scale Transformer for Stock Price Forecasting

Code for **MST-Net: A Multi-Scale Transformer Network with Price-based Sinusoidal Encoding for Vietnam Stock Price Prediction**, a hybrid Transformer and multi-scale CNN for closing-price forecasting on the Vietnamese stock market.

> Published at **ICTA 2025** · Tran Thi Kim Ngan, Ha Dung Nguyen, Thanh Binh Nguyen · [DOI: 10.1007/978-3-032-18316-3_23](https://doi.org/10.1007/978-3-032-18316-3_23)

**Result:** 26% lower RMSE than a Transformer baseline for next-day prediction (14.5% at 7 days, 4.9% at 14 days), and the best results against six baselines at every horizon.

## Model

```
OHLCV window (21 days)
   │
   ├─> Price-based Sinusoidal Encoding (PSE): learnable linear + sinusoidal transform of the mean OHLC price
   │
   ├─> Multi-scale 1-D CNN: kernels 3 / 5 / 7  ── short, medium and longer local patterns
   │
   └─> concat ─> 2 × Transformer encoder ─> max + average pooling ─> residual MLP ─> next close
```

- **Price-based Sinusoidal Encoding (PSE)** helps the model learn price-level cycles such as support/resistance and price-memory effects, complementing positional encoding. (In the code the layer is still named `Time2Vector`.)
- **Multi-scale convolutions** capture local patterns at three window sizes before attention models longer dependencies.
- **Loss:** 0.8 × Huber + 0.2 × MAE, robust to price spikes.
- **Metrics:** RMSE, MAE, MAPE, R², directional accuracy; horizons of 1, 7 and 14 days.

## Data

Daily OHLCV for nine Vietnamese stocks from January 2020 to January 2025 (16,055 samples), grouped into three behaviour types: stable (PLX, VCB, VNM), volatile (VHM, HPG, VIC) and cyclical (KDC, DPM, TCB). Collected from CafeF with [`trainingset/cafef_stock.py`](trainingset/cafef_stock.py). Chronological split 70/15/15.

## Baselines and ablations

| File | Model |
|---|---|
| [`mst_net/mst_net.py`](mst_net/mst_net.py) | **MST-Net** (full model) |
| [`mst_net/baseline.py`](mst_net/baseline.py) | Transformer baseline |
| [`mst_net/transformer_cnn.py`](mst_net/transformer_cnn.py), [`mst_net/trans_time2vector.py`](mst_net/trans_time2vector.py) | Ablations: without PSE / without multi-scale CNN |
| [`model_compare/`](model_compare/) | Baselines: GRU, Transformer, Transformer–CNN, Transformer–Time2Vector (the paper also compares Stacked LSTM and CNN–BiLSTM–Attention) |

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
