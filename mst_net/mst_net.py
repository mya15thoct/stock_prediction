
import os
import tensorflow as tf
# Cấu hình GPU và giảm xung đột
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

# Vô hiệu hóa việc log của cuBLAS để tránh lỗi đăng ký lặp
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Cấu hình GPU một cách đơn giản hơn
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Chỉ cho phép GPU tăng trưởng bộ nhớ khi cần
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU memory growth enabled for {len(gpus)} GPU(s)")
    except RuntimeError as e:
        print(f"Error configuring GPU: {e}")

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Giới hạn bộ nhớ GPU
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        
        # Chọn GPU đầu tiên
        tf.config.set_visible_devices(gpus[0], 'GPU')
    except RuntimeError as e:
        print(e)

import glob
import pandas as pd
import numpy as np
import argparse

# import random
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Dense, LSTM, Input, Dropout, LayerNormalization,
                                   GlobalMaxPooling1D, GlobalAveragePooling1D, Add,
                                   Conv1D, Concatenate, Layer)
from tensorflow import keras
from tensorflow.keras.utils import register_keras_serializable

from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score
# # Cố định seed
# SEED = 42
# random.seed(SEED)
# np.random.seed(SEED) 
# tf.random.set_seed(SEED)

# Define directories
data_dir = './trainingset'
results_dir = './results/MST-NET'

# Create results directory if it doesn't exist
os.makedirs(results_dir, exist_ok=True)

# Model Architecture Parameters
seq_len = 21
d_k = 32
d_v = 32
n_heads = 8
ff_dim = 256
batch_size = 32


# Time2Vector layer
class Time2Vector(Layer):
    def __init__(self, seq_len, **kwargs):
        super(Time2Vector, self).__init__()
        self.seq_len = seq_len

    def build(self, input_shape):
        self.weights_linear = self.add_weight(
            name='weight_linear',
            shape=(int(self.seq_len),),
            initializer='uniform',
            trainable=True)

        self.bias_linear = self.add_weight(
            name='bias_linear',
            shape=(int(self.seq_len),),
            initializer='uniform',
            trainable=True)

        self.weights_periodic = self.add_weight(
            name='weight_periodic',
            shape=(int(self.seq_len),),
            initializer='uniform',
            trainable=True)

        self.bias_periodic = self.add_weight(
            name='bias_periodic',
            shape=(int(self.seq_len),),
            initializer='uniform',
            trainable=True)

    def call(self, x):
        x = tf.math.reduce_mean(x[:,:,:4], axis=-1)
        time_linear = self.weights_linear * x + self.bias_linear
        time_linear = tf.expand_dims(time_linear, axis=-1)

        time_periodic = tf.math.sin(tf.multiply(x, self.weights_periodic) + self.bias_periodic)
        time_periodic = tf.expand_dims(time_periodic, axis=-1)
        return tf.concat([time_linear, time_periodic], axis=-1)

    def get_config(self):
        config = super().get_config().copy()
        config.update({'seq_len': self.seq_len})
        return config

# Attention layers
class SingleAttention(Layer):
    def __init__(self, d_k, d_v):
        super(SingleAttention, self).__init__()
        self.d_k = d_k
        self.d_v = d_v

    def build(self, input_shape):
        self.query = Dense(self.d_k, input_shape=input_shape,
                          kernel_initializer='glorot_uniform',
                          bias_initializer='glorot_uniform')

        self.key = Dense(self.d_k, input_shape=input_shape,
                        kernel_initializer='glorot_uniform',
                        bias_initializer='glorot_uniform')

        self.value = Dense(self.d_v, input_shape=input_shape,
                          kernel_initializer='glorot_uniform',
                          bias_initializer='glorot_uniform')

    def call(self, inputs):
        q = self.query(inputs[0])
        k = self.key(inputs[1])
        v = self.value(inputs[2])

        attn_weights = tf.matmul(q, k, transpose_b=True)
        attn_weights = tf.map_fn(lambda x: x/np.sqrt(self.d_k), attn_weights)
        attn_weights = tf.nn.softmax(attn_weights, axis=-1)

        return tf.matmul(attn_weights, v)

# MultiAttention layer
class MultiAttention(Layer):
    def __init__(self, d_k, d_v, n_heads):
        super(MultiAttention, self).__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.n_heads = n_heads
        self.attn_heads = list()

    def build(self, input_shape):
        for n in range(self.n_heads):
            self.attn_heads.append(SingleAttention(self.d_k, self.d_v))

        self.linear = Dense(input_shape[0][-1],
                          input_shape=input_shape,
                          kernel_initializer='glorot_uniform',
                          bias_initializer='glorot_uniform')

    def call(self, inputs):
        attn = [self.attn_heads[i](inputs) for i in range(self.n_heads)]
        concat_attn = tf.concat(attn, axis=-1)
        return self.linear(concat_attn)

class TransformerEncoder(Layer):
    def __init__(self, d_k, d_v, n_heads, ff_dim, dropout=0.12, **kwargs):
        super(TransformerEncoder, self).__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.n_heads = n_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout

    def build(self, input_shape):
        self.attn_multi = MultiAttention(self.d_k, self.d_v, self.n_heads)
        self.attn_dropout = Dropout(self.dropout_rate)
        self.attn_normalize = LayerNormalization(epsilon=1e-6)

        # Thêm một lớp Dense trước Conv1D
        self.ff_dense = Dense(self.ff_dim, activation='relu',
                            kernel_regularizer=l2(0.01))

        self.ff_conv1D_1 = Conv1D(filters=self.ff_dim, kernel_size=1,
                                 activation='relu',
                                 kernel_regularizer=l2(0.01))
        self.ff_conv1D_2 = Conv1D(filters=input_shape[0][-1], kernel_size=1,
                                 kernel_regularizer=l2(0.01))
        self.ff_dropout = Dropout(self.dropout_rate)
        self.ff_normalize = LayerNormalization(epsilon=1e-6)

    def call(self, inputs):
        attn_layer = self.attn_multi(inputs)
        attn_layer = self.attn_dropout(attn_layer)
        attn_layer = self.attn_normalize(inputs[0] + attn_layer)

        ff_layer = self.ff_dense(attn_layer)
        ff_layer = self.ff_conv1D_1(ff_layer)
        ff_layer = self.ff_conv1D_2(ff_layer)
        ff_layer = self.ff_dropout(ff_layer)

        return self.ff_normalize(attn_layer + ff_layer)

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'd_k': self.d_k,
            'd_v': self.d_v,
            'n_heads': self.n_heads,
            'ff_dim': self.ff_dim,
            'dropout_rate': self.dropout_rate
        })
        return config
def load_and_preprocess_data(file_path, start_date='2020-01-01', end_date='2025-01-01', seq_len=48):
    """
    Chuẩn bị dữ liệu từ file CSV với lọc theo ngày và xử lý lỗi, sau đó tiền xử lý cho việc huấn luyện mô hình
    Hàm này kết hợp chức năng của prepare_data() và load_and_preprocess_data() trước đây

    Args:
        file_path: Đường dẫn đến file CSV
        start_date: Ngày bắt đầu cho việc lọc dữ liệu
        end_date: Ngày kết thúc cho việc lọc dữ liệu
        seq_len: Số bước thời gian sử dụng cho dự đoán

    Returns:
        train_data, val_data, test_data: Tập dữ liệu train/val/test đã xử lý
        scaler: MinMaxScaler đã fit
        dates: Series các ngày
        close_price_index: Chỉ mục của close_price trong danh sách đặc trưng
    """

    
    # === Phần 1: Đọc và chuẩn bị dữ liệu từ CSV ===
    
    # Đọc CSV
    df = pd.read_csv(file_path)
    
    # Debug: in ra một số thông tin về dataframe để kiểm tra
    print(f"CSV columns: {df.columns.tolist()}")
    print(f"CSV shape: {df.shape}")
    print(f"First few rows BEFORE sorting:\n{df.head(2)}")
    
    # Kiểm tra xem cột 'date' có tồn tại không
    if 'date' not in df.columns:
        # Tìm cột có thể là cột ngày
        date_col_candidates = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower() or 'ngày' in col.lower()]
        
        if len(date_col_candidates) > 0:
            print(f"Warning: 'date' column not found. Using {date_col_candidates[0]} instead.")
            df.rename(columns={date_col_candidates[0]: 'date'}, inplace=True)
        else:
            raise ValueError("No date column found in CSV file")
    
    # Chuyển đổi cột ngày sang định dạng datetime và lọc theo khoảng ngày
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    # Loại bỏ các hàng có ngày không hợp lệ
    df = df.dropna(subset=['date'])
    
    # Kiểm tra xem các ngày có theo thứ tự ngược không (mới nhất đến cũ nhất)
    is_reverse_order = False
    if len(df) > 1:
        if df['date'].iloc[0] > df['date'].iloc[-1]:
            print("WARNING: Dates appear to be in reverse order (newest to oldest)")
            is_reverse_order = True
    
    # Lọc theo khoảng ngày
    df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
    
    # Sắp xếp theo ngày để đảm bảo thứ tự thời gian (cũ nhất đến mới nhất)
    df = df.sort_values('date', ascending=True)
    
    print(f"First few rows AFTER sorting:\n{df.head(2)}")
    print(f"Last few rows AFTER sorting:\n{df.tail(2)}")
    
    # === Phần 2: Xử lý và chuẩn bị các đặc trưng ===
    
    # Kiểm tra xem các đặc trưng cần thiết có tồn tại không
    required_features = ['open_price', 'close_price', 'high_price', 'low_price', 'volume_detail']
    
    # Tìm tên cột tương ứng trong dữ liệu thực tế
    feature_mapping = {}
    for feature in required_features:
        if feature in df.columns:
            feature_mapping[feature] = feature
        else:
            # Tìm tên cột tương tự
            candidates = [col for col in df.columns if feature.replace('_', '') in col.lower().replace('_', '') or
                          feature.replace('price', '') in col.lower()]
            if candidates:
                feature_mapping[feature] = candidates[0]
                print(f"Using '{candidates[0]}' for '{feature}'")
            else:
                raise ValueError(f"Column {feature} not found in CSV file and no suitable alternative found")
    
    # Tạo DataFrame với các cột đã ánh xạ
    data_df = df[[feature_mapping[f] for f in required_features]].copy()
    
    # Đổi tên cột về tên chuẩn
    inverse_mapping = {v: k for k, v in feature_mapping.items()}
    data_df.rename(columns=inverse_mapping, inplace=True)
    
    # Chuyển đổi sang số và xử lý giá trị thiếu
    for col in data_df.columns:
        data_df[col] = pd.to_numeric(data_df[col], errors='coerce')
    
    # Điền giá trị thiếu (nếu có)
    data_df = data_df.ffill().bfill()
    
    # Kiểm tra dữ liệu cuối cùng
    if data_df.isnull().any().any():
        print("Warning: There are still some missing values after filling. Using zeros.")
        data_df = data_df.fillna(0)
    
    # === Phần 3: Sắp xếp lại cột và chuẩn hóa dữ liệu ===
    
    # Đảm bảo close_price là cột đầu tiên để tương thích với code gốc
    reordered_columns = ['close_price', 'open_price', 'high_price', 'low_price', 'volume_detail']
    data_df = data_df[reordered_columns]
    
    # Lưu index của close_price
    close_price_index = reordered_columns.index('close_price')
    
    # Thực hiện scaling
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data_df)
    
    # === Phần 4: Phân chia dữ liệu ===
    
    # Chia dữ liệu (70% train, 15% validation, 15% test)
    total_samples = len(scaled_data)
    train_size = int(0.7 * total_samples)
    val_size = int(0.15 * total_samples)
    
    train_data = scaled_data[:train_size]
    val_data = scaled_data[train_size:train_size+val_size]
    test_data = scaled_data[train_size+val_size:]
    
    # In ra thông tin
    print(f"Data shape: {scaled_data.shape}")
    print(f"Training data: {train_data.shape}")
    print(f"Validation data: {val_data.shape}")
    print(f"Test data: {test_data.shape}")
    
    return train_data, val_data, test_data, scaler, df['date'], close_price_index


def prepare_sequences(data, seq_len, close_price_index):
    """
    Chuẩn bị chuỗi dữ liệu đầu vào và đầu ra cho mô hình
    
    Args:
        data: Dữ liệu đã chuẩn hóa
        seq_len: Độ dài chuỗi đầu vào
        close_price_index: Chỉ mục của giá đóng cửa
        
    Returns:
        X, y: Tập dữ liệu đầu vào và đầu ra
    """
    
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        y.append(data[i, close_price_index])
    return np.array(X), np.array(y)

def calculate_all_metrics(actual, predicted):
    """
    Tính toán tất cả các metrics cần thiết cho đánh giá mô hình
    
    Args:
        actual: giá thực tế
        predicted: giá dự đoán
        
    Returns:
        dict: dictionary chứa tất cả các metrics
    """
    # Metrics cơ bản
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)  # Thêm RMSE
    mae = mean_absolute_error(actual, predicted)
    mape = mean_absolute_percentage_error(actual, predicted) * 100
    r2 = r2_score(actual, predicted)
    # Tính toán thay đổi ngày-qua-ngày cho metrics bổ sung
    if len(actual) > 1:
        actual_diff = np.diff(actual)
        predicted_diff = np.diff(predicted)
        
        # Directional Accuracy (DA)
        direction_actual = np.sign(actual_diff)
        direction_predicted = np.sign(predicted_diff)
        da = np.mean(direction_actual == direction_predicted) * 100
        
        # Variance Ratio (VR)
        var_actual = np.var(actual_diff)
        var_predicted = np.var(predicted_diff)
        vr = var_predicted / var_actual if var_actual > 0 else np.nan
        
        # Theil's U-statistic
        u1_numerator = np.sum((predicted[1:] - actual[1:])**2)
        u1_denominator = np.sum(actual[1:]**2)
        u1 = np.sqrt(u1_numerator / u1_denominator) if u1_denominator > 0 else np.nan
        
        # U2 (so sánh với naive prediction)
        naive_prediction = actual[:-1]
        u2_numerator = np.sum((predicted[1:] - actual[1:])**2)
        u2_denominator = np.sum((actual[1:] - naive_prediction)**2)
        u2 = np.sqrt(u2_numerator / u2_denominator) if u2_denominator > 0 else np.nan
    else:
        da = vr = u1 = u2 = np.nan
    
    return {
        'mse': mse,
        'rmse': rmse,  # Thêm RMSE vào kết quả
        'mae': mae,
        'mape': mape,
        'da': da,
        'vr': vr,
        'theil_u1': u1,
        'theil_u2': u2,
        'r2': r2
    }

def categorize_stock(ticker, data=None):
    """
    Phân loại cổ phiếu thành ba loại: ổn định, biến động cao và có tính chu kỳ
    
    Args:
        ticker: Mã cổ phiếu
        data: Dữ liệu cổ phiếu (không bắt buộc - chỉ khi cần tính toán động)
        
    Returns:
        str: Loại cổ phiếu ('stable', 'volatile', 'cyclical')
    """
    # Danh sách cổ phiếu đã được phân loại trước
    stable_stocks = ['VCB', 'VNM', 'PLX']
    volatile_stocks = ['HPG', 'VIC', 'VHM']
    cyclical_stocks = ['TCB', 'DPM', 'KDC']
    
    # Xác định loại cổ phiếu dựa trên mã
    if ticker in stable_stocks:
        return 'stable'
    elif ticker in volatile_stocks:
        return 'volatile'
    elif ticker in cyclical_stocks:
        return 'cyclical'
    
    # Nếu cổ phiếu không có trong danh sách, thì tính toán động dựa trên dữ liệu
    if data is not None:
        # Tính độ biến động (volatility) dựa trên dữ liệu
        # Chuyển đổi sang giá thực tế (nếu cần)
        if hasattr(data, 'values'):
            prices = data.values
        else:
            prices = data
        
        # Tính toán lợi nhuận hàng ngày
        returns = np.diff(prices) / prices[:-1]
        
        # Tính độ biến động (volatility) là độ lệch chuẩn của lợi nhuận
        volatility = np.std(returns) * 100
        
        # Kiểm tra tính chu kỳ bằng cách phân tích tự tương quan
        acf_values = np.correlate(returns, returns, mode='full')
        acf_values = acf_values[len(acf_values)//2:]
        acf_values = acf_values / acf_values[0]
        
        # Tính chỉ số chu kỳ (cyclicality index)
        max_lag = min(60, len(acf_values) - 1)
        acf_peaks = [i for i in range(1, max_lag) if acf_values[i] > acf_values[i-1] and acf_values[i] > acf_values[i+1]]
        cyclicality = np.mean([acf_values[i] for i in acf_peaks]) if acf_peaks else 0
        
        # Phân loại dựa trên độ biến động và tính chu kỳ
        if volatility < 2:  # Ngưỡng thấp cho cổ phiếu ổn định
            return 'stable'
        elif cyclicality > 0.2:  # Ngưỡng cao cho tính chu kỳ
            return 'cyclical'
        else:
            return 'volatile'
    
    # Mặc định là 'volatile' nếu không có thông tin
    return 'volatile'
def evaluate_time_horizons(ticker, model, last_sequence, scaler, dates, actual_future_data=None):
    """
    Đánh giá hiệu suất của mô hình theo các khung thời gian khác nhau.
    
    Args:
        ticker: Mã cổ phiếu
        model: Mô hình đã được huấn luyện
        last_sequence: Chuỗi dữ liệu cuối cùng cho dự đoán
        scaler: MinMaxScaler đã được fit
        dates: Series các ngày
        actual_future_data: Dữ liệu thực tế trong tương lai (nếu có)
        
    Returns:
        dict: Metrics theo từng khung thời gian
    """
    # Danh sách các khung thời gian cần đánh giá
    time_horizons = [7, 30, 90]
    
    # Dictionary để lưu kết quả
    results = {}
    
    # Ngày cuối cùng trong tập dữ liệu
    last_date = dates.iloc[-1]
    
    # Dự đoán và đánh giá cho từng khung thời gian
    for horizon in time_horizons:
        # Dự đoán
        predictions = predict_future(model, last_sequence, scaler, horizon)
        
        # Tạo ngày cho tương lai
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon)
        
        # Lưu dự đoán
        results[f'{horizon}d'] = {
            'dates': future_dates,
            'predictions': predictions
        }
        
        # Nếu có dữ liệu thực tế, tính toán metrics
        if actual_future_data is not None and len(actual_future_data) >= horizon:
            actual = actual_future_data[:horizon]
            metrics = calculate_all_metrics(actual, predictions[:len(actual)])
            results[f'{horizon}d']['metrics'] = metrics
    
    # Lưu kết quả vào file CSV
    output_file = f"{results_dir}/{ticker}_time_horizon_predictions.csv"
    
    # Tạo DataFrame từ kết quả
    data = []
    for horizon, result in results.items():
        for i, (date, pred) in enumerate(zip(result['dates'], result['predictions'])):
            data.append({
                'ticker': ticker,
                'date': date,
                'prediction': pred,
                'horizon': horizon,
                'days_ahead': i + 1
            })
    
    # Lưu thành DataFrame và xuất ra CSV
    horizon_df = pd.DataFrame(data)
    horizon_df.to_csv(output_file, index=False)
    
    return results
def compare_stock_categories(all_results):
    """
    So sánh hiệu suất của mô hình theo các loại cổ phiếu khác nhau
    
    Args:
        all_results: List kết quả từ việc xử lý các cổ phiếu
        
    Returns:
        DataFrame: DataFrame chứa kết quả so sánh
    """
    # Tạo dictionary để nhóm kết quả theo loại cổ phiếu
    category_results = {
        'stable': [],
        'volatile': [],
        'cyclical': []
    }
    
    # Đặt các metrics cần phân tích
    metrics_to_analyze = ['mse', 'rmse', 'mae', 'mape', 'da', 'theil_u2', 'r2']
    
    # Phân loại kết quả theo loại cổ phiếu
    for result in all_results:
        ticker = result['ticker']
        metrics = result['metrics']
        category = categorize_stock(ticker)
        
        # Thêm kết quả vào danh sách tương ứng
        category_results[category].append({
            'ticker': ticker,
            'category': category,
            **{metric: metrics[metric] for metric in metrics_to_analyze}
        })
    
    # Tính toán các metrics trung bình cho mỗi loại
    category_avg = {}
    for category, results in category_results.items():
        if results:  # Kiểm tra nếu danh sách không rỗng
            # Tính trung bình của mỗi metric
            avg_metrics = {}
            for metric in metrics_to_analyze:
                avg_metrics[metric] = np.mean([r[metric] for r in results])
            
            category_avg[category] = avg_metrics
        else:
            # Nếu không có cổ phiếu trong loại này
            category_avg[category] = {metric: np.nan for metric in metrics_to_analyze}
    
    # Tạo DataFrame để lưu kết quả chi tiết cho từng cổ phiếu
    detailed_rows = []
    for category, results in category_results.items():
        for result in results:
            detailed_rows.append({
                'ticker': result['ticker'],
                'category': category,
                **{metric: result[metric] for metric in metrics_to_analyze}
            })
    
    detailed_df = pd.DataFrame(detailed_rows)
    
    # Tạo DataFrame cho kết quả trung bình theo loại
    summary_rows = []
    for category, avg_metrics in category_avg.items():
        summary_rows.append({
            'ticker': f'Avg_{category}',
            'category': category,
            **avg_metrics
        })
    
    summary_df = pd.DataFrame(summary_rows)
    
    # Gộp hai DataFrame
    combined_df = pd.concat([detailed_df, summary_df])
    
    # Lưu kết quả
    combined_df.to_csv(f"{results_dir}/stock_category_comparison.csv", index=False)
    
    # Tạo bảng pivot để so sánh các loại cổ phiếu
    pivot_df = pd.DataFrame({
        'Metric': metrics_to_analyze,
        'Stable Stocks': [category_avg['stable'][m] for m in metrics_to_analyze],
        'Volatile Stocks': [category_avg['volatile'][m] for m in metrics_to_analyze],
        'Cyclical Stocks': [category_avg['cyclical'][m] for m in metrics_to_analyze]
    })
    
    pivot_df.to_csv(f"{results_dir}/category_metrics_summary.csv", index=False)
    
    return combined_df, pivot_df


def compare_time_horizons(results_dir):
    """
    So sánh hiệu suất của các dự đoán theo các khung thời gian khác nhau
    
    Args:
        results_dir: Thư mục kết quả
        
    Returns:
        DataFrame: DataFrame chứa kết quả so sánh
    """
    # Tìm tất cả các file CSV chứa dự đoán theo khung thời gian
    horizon_files = glob.glob(os.path.join(results_dir, "*_time_horizon_predictions.csv"))
    
    if not horizon_files:
        print("Không tìm thấy file dự đoán theo khung thời gian nào!")
        return None
    
    # Đọc và gộp tất cả dữ liệu
    all_horizons_df = pd.concat([pd.read_csv(file) for file in horizon_files])
    
    # Lọc để chỉ lấy các bản ghi có days_ahead <= 7 (để so sánh công bằng)
    filtered_df = all_horizons_df[all_horizons_df['days_ahead'] <= 7]
    
    # Tạo DataFrame pivot để so sánh các khung thời gian
    ticker_categories = {}
    for ticker in filtered_df['ticker'].unique():
        ticker_categories[ticker] = categorize_stock(ticker)
    
    # Thêm cột category vào DataFrame
    filtered_df['category'] = filtered_df['ticker'].map(ticker_categories)
    
    # Tính các giá trị trung bình cho mỗi ticker và horizon
    horizon_avg = filtered_df.groupby(['ticker', 'horizon', 'category'])['prediction'].agg(['mean', 'std']).reset_index()
    
    # Tính các giá trị trung bình cho mỗi category và horizon
    category_avg = filtered_df.groupby(['category', 'horizon'])['prediction'].agg(['mean', 'std', 'count']).reset_index()
    
    # Tạo pivot table cho category và horizon
    category_pivot = pd.pivot_table(
        category_avg, 
        values='mean', 
        index='category',
        columns='horizon',
        aggfunc='mean'
    )
    
    # Lưu các DataFrame
    horizon_avg.to_csv(f"{results_dir}/ticker_horizon_comparison.csv", index=False)
    category_avg.to_csv(f"{results_dir}/category_horizon_comparison.csv", index=False)
    category_pivot.to_csv(f"{results_dir}/category_horizon_pivot.csv")
    
    # Tạo DataFrame để báo cáo sự khác biệt giữa các khung thời gian
    ticker_horizon_diff = {}
    
    for ticker in filtered_df['ticker'].unique():
        ticker_data = filtered_df[filtered_df['ticker'] == ticker]
        category = ticker_categories[ticker]
        
        # Tính giá trị trung bình cho mỗi horizon
        avg_7d = ticker_data[ticker_data['horizon'] == '7d']['prediction'].mean()
        avg_30d = ticker_data[ticker_data['horizon'] == '30d']['prediction'].mean()
        avg_90d = ticker_data[ticker_data['horizon'] == '90d']['prediction'].mean() if '90d' in ticker_data['horizon'].values else np.nan
        
        # Tính phần trăm thay đổi
        pct_change_30d = ((avg_30d - avg_7d) / avg_7d * 100) if avg_7d else np.nan
        pct_change_90d = ((avg_90d - avg_7d) / avg_7d * 100) if avg_7d and not np.isnan(avg_90d) else np.nan
        
        ticker_horizon_diff[ticker] = {
            'ticker': ticker,
            'category': category,
            'avg_7d': avg_7d,
            'avg_30d': avg_30d,
            'avg_90d': avg_90d,
            'pct_change_30d': pct_change_30d,
            'pct_change_90d': pct_change_90d
        }
    
    horizon_diff_df = pd.DataFrame(list(ticker_horizon_diff.values()))
    horizon_diff_df.to_csv(f"{results_dir}/horizon_percentage_changes.csv", index=False)
    
    return {
        'horizon_avg': horizon_avg,
        'category_avg': category_avg,
        'category_pivot': category_pivot,
        'horizon_diff': horizon_diff_df
    }

def evaluate_future_predictions(model, test_data, scaler, dates, close_price_index, evaluation_windows=[7, 30, 90]):
    """
    Đánh giá khả năng dự đoán tương lai của mô hình bằng cách so sánh với dữ liệu thực tế
    
    Args:
        model: Mô hình đã được huấn luyện
        test_data: Dữ liệu kiểm tra
        scaler: MinMaxScaler đã được fit
        dates: Series các ngày
        close_price_index: Chỉ mục của giá đóng cửa
        evaluation_windows: Danh sách các cửa sổ đánh giá (tính bằng ngày)
        
    Returns:
        dict: Dictionary chứa kết quả đánh giá
    """
    results = {}
    seq_len = 21  # Lấy từ tham số chung
    
    # Số lượng dữ liệu kiểm tra
    n_test = len(test_data)
    
    # Kiểm tra xem có đủ dữ liệu để đánh giá không
    if n_test <= max(evaluation_windows) + seq_len:
        print(f"Không đủ dữ liệu để đánh giá. Cần ít nhất {max(evaluation_windows) + seq_len + 1} điểm dữ liệu.")
        return results
    
    # Đánh giá cho từng cửa sổ
    for window in evaluation_windows:
        all_actual = []
        all_predicted = []
        evaluation_points = []
        
        # Thực hiện đánh giá tại nhiều điểm trong tập kiểm tra
        for i in range(seq_len, n_test - window, window):
            # Lấy chuỗi đầu vào
            input_seq = test_data[i-seq_len:i]
            
            # Dự đoán giá trị cho cửa sổ đánh giá
            predictions = predict_future(model, input_seq, scaler, window)
            
            # Lấy giá trị thực tế trong cùng khoảng thời gian
            actual_values = scaler.inverse_transform(test_data[i:i+window])[:, close_price_index]
            
            # Cắt dự đoán nếu cần
            predictions = predictions[:len(actual_values)]
            
            # Lưu kết quả
            all_actual.extend(actual_values)
            all_predicted.extend(predictions)
            evaluation_points.append(i)
        
        # Tính metrics
        metrics = calculate_all_metrics(np.array(all_actual), np.array(all_predicted))
        results[f'{window}d'] = {
            'metrics': metrics,
            'actual': all_actual,
            'predicted': all_predicted,
            'evaluation_points': evaluation_points
        }
        
        # In kết quả
        print(f"\nDự đoán {window} ngày:")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  MAE: {metrics['mae']:.4f}")
        print(f"  MAPE: {metrics['mape']:.4f}%")
        print(f"  DA: {metrics['da']:.2f}%")
        print(f"  R²: {metrics['r2']:.4f}")
    
    return results

# Prepare sequences
def prepare_sequences(data, seq_len, close_price_index):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        y.append(data[i, close_price_index])  # Dùng close_price_index
    return np.array(X), np.array(y)

@tf.keras.utils.register_keras_serializable()

def custom_loss(y_true, y_pred):
    huber_loss = tf.keras.losses.Huber(delta=1.0)(y_true, y_pred)
    mae_loss = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)
    return 0.8 * huber_loss + 0.2 * mae_loss
# Create model
def create_model():
    time_embedding = Time2Vector(seq_len)

    attn_layer1 = TransformerEncoder(d_k, d_v, n_heads, ff_dim, dropout=0.1)
    attn_layer2 = TransformerEncoder(d_k, d_v, n_heads, ff_dim, dropout=0.1)

    in_seq = Input(shape=(seq_len, 5))
    x = time_embedding(in_seq)
    x = Concatenate(axis=-1)([in_seq, x])

    # Thêm CNN layers để học local patterns
    conv1 = Conv1D(filters=64, kernel_size=3, padding='same', activation='relu')(x)
    conv1 = Dropout(0.15)(conv1)
    conv2 = Conv1D(filters=48, kernel_size=5, padding='same', activation='relu')(x)
    conv2 = Dropout(0.1)(conv2)
    conv3 = Conv1D(filters=32, kernel_size=7, padding='same', activation='relu')(x)
    conv3 = Dropout(0.05)(conv3)

    # Concatenate các features từ CNN
    x = Concatenate(axis=-1)([x, conv1, conv2, conv3])

    # Transformer layers
    x = attn_layer1((x, x, x))
    x = attn_layer2((x, x, x))

    # Pooling với nhiều kernel sizes
    max_pool = GlobalMaxPooling1D()(x)
    avg_pool = GlobalAveragePooling1D()(x)
    x = Concatenate()([max_pool, avg_pool])

    # Dense layers với residual connections
    dense1 = Dense(128, activation='relu')(x)
    x = LayerNormalization()(dense1)
    x = Dropout(0.1)(x)

    dense2 = Dense(64, activation='relu')(x)
    x = LayerNormalization()(dense2)
    x = Dropout(0.1)(x)
    x = Add()([x, Dense(64, activation='relu')(dense1)])  # Residual connection

    out = Dense(1, activation='linear')(x)

    model = Model(inputs=in_seq, outputs=out)
    model.compile(
        loss=custom_loss,
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001,
            beta_1=0.9,
            beta_2=0.999
        ),
        metrics=['mae', 'mape']
    )
    return model
def plot_test_performance_comparison(ticker, test_dates,test_actual, test_predicted, stock_category, test_metrics):

    plt.rcParams.update({
        'font.size': 22,           # Tăng kích thước font chung
        'axes.titlesize': 26,      # Tăng kích thước tiêu đề
        'axes.labelsize': 20,      # Tăng kích thước nhãn trục
        'xtick.labelsize': 19,     # Tăng kích thước nhãn trục x
        'ytick.labelsize': 18,     # Tăng kích thước nhãn trục y
        'legend.fontsize': 23,     # Tăng kích thước chú thích

    })
    plt.figure(figsize=(12,8))
    plt.title(f"Test Set Performance: {ticker} ( {stock_category} stock)", fontsize = 28)

    #Actual prices
    plt.plot(test_dates[seq_len:], test_actual[seq_len:], 'b-',
             linewidth = 2.5, label='Actual Price')
    
    #Predicted prices
    plt.plot(test_dates[seq_len:], test_predicted[seq_len:], 'r--',
             linewidth=2.5, label = 'MST-Net Prediction')
    
    #Give metricrs
    rmse = test_metrics['rmse']
    mae = test_metrics['mae']
    mape = test_metrics['mape']
    r2 = test_metrics['r2']


    plt.xlabel('Date', fontsize=25)
    plt.ylabel('Price', fontsize=25)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=23)

    #Save
    plt.tight_layout()
    plt.savefig(f"{results_dir}/{ticker}_test_performance.png", dpi=300)
    plt.close()
# Function to predict future values
def predict_future(model, last_sequence, scaler, n_days):
    """
    Dự đoán giá cổ phiếu trong tương lai với các cải tiến để tạo dự báo thực tế hơn
    
    Args:
        model: Mô hình đã được huấn luyện
        last_sequence: Chuỗi dữ liệu cuối cùng từ tập test
        scaler: MinMaxScaler đã được fit
        n_days: Số ngày cần dự đoán
        
    Returns:
        predictions: Mảng giá đóng cửa dự đoán
    """
    predictions = []
    current_sequence = last_sequence.copy()
    
    # Tên các đặc trưng
    feature_names = ['close_price', 'open_price', 'high_price', 'low_price', 'volume_detail']
    
    # Phân tích dữ liệu lịch sử để ước tính biến động
    historical_data = scaler.inverse_transform(current_sequence)
    historical_prices = historical_data[:, 0]
    
    # Tính toán biến động và xu hướng dựa trên dữ liệu lịch sử
    price_changes = np.diff(historical_prices)
    pct_changes = price_changes / historical_prices[:-1]
    avg_change = np.mean(pct_changes)
    volatility = np.std(pct_changes)
    
    # Xác định xu hướng gần đây (10 ngày gần nhất)
    recent_trend = np.mean(pct_changes[-10:])
    
    # Tính giá trung bình và phạm vi dao động
    historical_mean = np.mean(historical_prices)
    price_range = np.max(historical_prices) - np.min(historical_prices)
    
    # Giá cuối cùng từ dữ liệu lịch sử
    last_close = historical_data[-1, 0]
    last_high = historical_data[-1, 2]
    last_low = historical_data[-1, 3]
    
    # Xác định các mức hỗ trợ và kháng cự đơn giản
    support_level = np.percentile(historical_prices, 25)  # Mức hỗ trợ ở phân vị 25%
    resistance_level = np.percentile(historical_prices, 75)  # Mức kháng cự ở phân vị 75%
    
    # Giới hạn biến động hàng ngày
    max_daily_change = min(0.03, volatility * 3)  # Tối đa 3% hoặc 3 lần độ lệch chuẩn
    
    # Xác định hệ số suy giảm cho dự báo dài hạn
    decay_rate = 0.95
    
    for i in range(n_days):
        # Dự đoán bằng mô hình
        pred = model.predict(current_sequence.reshape(1, len(current_sequence), 5), verbose=0)
        
        # Chuyển đổi dự đoán về định dạng giống với dữ liệu đầu vào
        pred_df = pd.DataFrame([[pred[0][0], 0, 0, 0, 0]], columns=feature_names)
        pred_close = scaler.inverse_transform(pred_df)[0][0]
        
        # Giá trước đó để tính toán % thay đổi
        prev_close = predictions[-1] if i > 0 else last_close
        
        # Áp dụng hệ số suy giảm cho dự báo dài hạn
        if i > 10:
            # Tính ảnh hưởng của xu hướng lịch sử
            trend_prediction = prev_close * (1 + recent_trend)
            
            # Tính ảnh hưởng của hồi quy về giá trị trung bình
            mean_reversion_strength = min(0.005 * (i - 10), 0.3)  # Tăng dần đến 30%
            mean_reversion = historical_mean
            
            # Tính ảnh hưởng của mức hỗ trợ/kháng cự
            if pred_close > resistance_level:
                # Tăng sức mạnh hồi quy nếu vượt mức kháng cự
                mean_reversion_strength += 0.05 * min(i, 5)
            elif pred_close < support_level:
                # Tăng sức mạnh hồi quy nếu dưới mức hỗ trợ
                mean_reversion_strength += 0.05 * min(i, 5)
            
            # Hệ số suy giảm tăng theo thời gian
            decay_factor = decay_rate ** min((i - 10), 20)
            
            # Kết hợp dự đoán của mô hình với các yếu tố khác
            pred_close = (pred_close * decay_factor + 
                         trend_prediction * (1 - decay_factor) * 0.5 +
                         mean_reversion * mean_reversion_strength)
        
        # Thêm một lượng nhiễu nhỏ
        noise_factor = min(0.001 * (i + 1), 0.01)  # Giới hạn tối đa 1%
        noise = np.random.normal(0, volatility * noise_factor)
        pred_close += noise
        
        # Giới hạn biến động hàng ngày
        max_change = max_daily_change * (1 + 0.1 * i)  # Tăng giới hạn theo thời gian
        max_change = min(max_change, 0.05)  # Không quá 5%
        
        max_price = prev_close * (1 + max_change)
        min_price = prev_close * (1 - max_change)
        pred_close = min(max_price, max(min_price, pred_close))
        
        # Đảm bảo giá không âm
        pred_close = max(pred_close, 0)
        
        # Tạo dữ liệu khác (high, low, open, volume) dựa trên dự đoán giá đóng cửa
        # Giá mở cửa gần với giá đóng cửa ngày hôm trước
        new_open = prev_close * (1 + np.random.normal(0, 0.005))
        
        # Giá cao nhất và thấp nhất phải hợp lý so với giá mở cửa và đóng cửa
        new_high = max(new_open, pred_close) * (1 + np.random.uniform(0, 0.005))
        new_low = min(new_open, pred_close) * (1 - np.random.uniform(0, 0.005))
        
        # Khối lượng giao dịch dựa trên trung bình khối lượng gần đây với biến động
        recent_volumes = historical_data[-5:, 4]
        avg_volume = np.mean(recent_volumes)
        
        # Thêm tương quan khối lượng-giá: biến động giá lớn = khối lượng cao hơn
        price_move_pct = abs((pred_close - prev_close) / prev_close)
        volume_factor = 1.0 + 5.0 * (price_move_pct / max_daily_change)
        new_volume = avg_volume * volume_factor * (1 + np.random.normal(0, 0.1))
        
        # Đảm bảo khối lượng không âm
        new_volume = max(new_volume, 0)
        
        # Tạo dữ liệu mới để cập nhật chuỗi
        new_data = pd.DataFrame([[pred_close, new_open, new_high, new_low, new_volume]], 
                               columns=feature_names)
        new_row = scaler.transform(new_data)[0]
        
        # Cập nhật chuỗi hiện tại bằng cách loại bỏ phần tử đầu tiên và thêm dự đoán mới
        current_sequence = np.vstack([current_sequence[1:], new_row])
        
        # Lưu giá đóng cửa dự đoán
        predictions.append(pred_close)
    
    return np.array(predictions)


# Plot results function
def plot_results(train_data, train_pred, val_data, val_pred, test_data, test_pred, dates, ticker):
    fig = plt.figure(figsize=(15,20))
    st = fig.suptitle(f"{ticker} Stock Price Prediction - Transformer + TimeEmbedding Model", fontsize=22)
    st.set_y(0.92)

    # Plot training data
    ax1 = fig.add_subplot(311)
    train_dates = dates[:len(train_data)]
    original_prices = scaler.inverse_transform(train_data)[:, 0]
    predicted_prices = scaler.inverse_transform(train_pred)[:, 0]

    ax1.plot(train_dates, original_prices, label='Actual Price')
    ax1.plot(train_dates[seq_len:], predicted_prices[seq_len:], label='Predicted Price')
    ax1.set_title("Training Data", fontsize=18)
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Price')
    ax1.legend()

    # Plot validation data
    ax2 = fig.add_subplot(312)
    val_dates = dates[len(train_data):len(train_data)+len(val_data)]
    original_prices = scaler.inverse_transform(val_data)[:, 0]
    predicted_prices = scaler.inverse_transform(val_pred)[:, 0]

    ax2.plot(val_dates, original_prices, label='Actual Price')
    ax2.plot(val_dates[seq_len:], predicted_prices[seq_len:], label='Predicted Price')
    ax2.set_title("Validation Data", fontsize=18)
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Price')
    ax2.legend()

    # Plot test data
    ax3 = fig.add_subplot(313)
    test_dates = dates[len(train_data)+len(val_data):]
    original_prices = scaler.inverse_transform(test_data)[:, 0]
    predicted_prices = scaler.inverse_transform(test_pred)[:, 0]

    ax3.plot(test_dates, original_prices, label='Actual Price')
    ax3.plot(test_dates[seq_len:], predicted_prices[seq_len:], label='Predicted Price')
    ax3.set_title("Test Data", fontsize=18)
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Price')
    ax3.legend()

    plt.tight_layout()
    plt.savefig(f"{results_dir}/{ticker}_prediction_results.png")
    plt.close()

# Plot model metrics
def plot_model_metrics(history, ticker):
    plt.figure(figsize=(15,20))
    plt.suptitle(f"{ticker} Stock Price - Transformer + TimeEmbedding Model Metrics", fontsize=22)

    # Plot model loss
    plt.subplot(311)
    plt.plot(history.history['loss'], label='Training loss (MSE)')
    plt.plot(history.history['val_loss'], label='Validation loss (MSE)')
    plt.title("Model loss", fontsize=18)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend(loc="best", fontsize=12)

    # Plot MAE
    plt.subplot(312)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title("Mean Absolute Error", fontsize=18)
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend(loc="best", fontsize=12)

    # Plot MAPE
    plt.subplot(313)
    plt.plot(history.history['mape'], label='Training MAPE')
    plt.plot(history.history['val_mape'], label='Validation MAPE')
    plt.title("Mean Absolute Percentage Error", fontsize=18)
    plt.xlabel('Epoch')
    plt.ylabel('MAPE (%)')
    plt.legend(loc="best", fontsize=12)

    plt.tight_layout()
    plt.savefig(f"{results_dir}/{ticker}_training_metrics.png")
    plt.close()

# Plot future predictions
def plot_future_predictions(historical_dates, historical_prices, future_dates, predictions, ticker, days):
    plt.figure(figsize=(15,10))
    plt.title(f"{days}-Day Stock Price Predictions for {ticker}", fontsize=16)
    plt.plot(historical_dates, historical_prices, label='Historical', color='blue')
    plt.plot(future_dates, predictions, label=f'{days}-day forecast',
             color='green' if days == 7 else 'orange')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{results_dir}/{ticker}_future_{days}days.png")
    plt.close()
def plot_combined_forecasts(historical_dates, historical_prices,
                           future_dates_7d, predictions_7d,
                           future_dates_30d, predictions_30d,
                           future_dates_90d, predictions_90d,
                           ticker):
    """
    Tạo biểu đồ tổng hợp cho tất cả dự đoán
    """
    plt.figure(figsize=(16, 10))
    plt.title(f"Combined Forecasts for {ticker}", fontsize=18)

    # Chuyển đổi historical_dates thành mảng numpy nếu nó là pandas Series
    if isinstance(historical_dates, pd.Series):
        historical_dates_array = historical_dates.values
    else:
        historical_dates_array = historical_dates

    # Plot historical data
    plt.plot(historical_dates_array, historical_prices, 'b-', linewidth=2, label='Historical')

    # Plot 7-day forecast
    plt.plot(future_dates_7d, predictions_7d, 'g-', linewidth=2, label='7-day Forecast')

    # Plot 30-day forecast
    plt.plot(future_dates_30d, predictions_30d, 'orange', linewidth=2, label='30-day Forecast')

    # Plot 90-day forecast
    plt.plot(future_dates_90d, predictions_90d, 'r-', linewidth=2, label='90-day Forecast')

    # Highlight the last actual point
    plt.scatter(historical_dates_array[-1], historical_prices[-1], s=100, c='black', zorder=5)
    plt.annotate('Last Known Price',
                (historical_dates_array[-1], historical_prices[-1]),
                xytext=(15, -15),
                textcoords='offset points',
                arrowprops=dict(arrowstyle='->'))

    # Add confidence intervals for long-term predictions (90 days)
    plt.fill_between(future_dates_90d,
                     predictions_90d * 0.9,
                     predictions_90d * 1.1,
                     color='r', alpha=0.1,
                     label='90-day Uncertainty')

    plt.xlabel('Date', fontsize=14)
    plt.ylabel('Price', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best', fontsize=12)

    # Add text showing prediction changes
    start_price = historical_prices[-1]
    end_7d = predictions_7d[-1]
    end_30d = predictions_30d[-1]
    end_90d = predictions_90d[-1]

    change_7d = (end_7d - start_price) / start_price * 100
    change_30d = (end_30d - start_price) / start_price * 100
    change_90d = (end_90d - start_price) / start_price * 100

    plt.figtext(0.15, 0.02,
                f"7-day change: {change_7d:.2f}%  |  "
                f"30-day change: {change_30d:.2f}%  |  "
                f"90-day change: {change_90d:.2f}%",
                fontsize=12)

    plt.tight_layout()
    plt.savefig(f"{results_dir}/{ticker}_combined_forecasts.png")
    plt.close()


# Main function to process each stock file
def process_stock_file(file_path, verbose=True):
    # Extract ticker from filename
    ticker = os.path.splitext(os.path.basename(file_path))[0]
    print(f"\n{'='*50}\nProcessing {ticker}\n{'='*50}")

    # Xác định loại cổ phiếu
    stock_category = categorize_stock(ticker)
    print(f"Loại cổ phiếu: {stock_category}")

    # Load and preprocess data
    global train_data, val_data, test_data, scaler, dates, close_price_index
    train_data, val_data, test_data, scaler, dates, close_price_index = load_and_preprocess_data(file_path)

    # Create sequences
    X_train, y_train = prepare_sequences(train_data, seq_len, close_price_index)
    X_val, y_val = prepare_sequences(val_data, seq_len, close_price_index)
    X_test, y_test = prepare_sequences(test_data, seq_len, close_price_index)

    print('Training set shape', X_train.shape, y_train.shape)
    print('Validation set shape', X_val.shape, y_val.shape)
    print('Testing set shape', X_test.shape, y_test.shape)

    # Create model
    model = create_model()
    if verbose:
        model.summary()

    # Define callbacks
    checkpoint_path = f"{results_dir}/{ticker}best_model.keras"
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path,
        monitor='val_loss',
        save_best_only=True,
        verbose=verbose
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=25,
        restore_best_weights=True,
        verbose=verbose
    )
    
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-6,
        verbose=verbose
    )

    callbacks = [
        checkpoint,
        early_stopping,
        reduce_lr,
    ]

    # Huấn luyện mô hình
    history = model.fit(
        X_train, y_train,
        batch_size=batch_size,
        epochs=100,
        callbacks=callbacks,
        validation_data=(X_val, y_val),
        verbose=1 if verbose else 0
    )
    
    # Load best model
    custom_objects = {
        'Time2Vector': Time2Vector,
        'SingleAttention': SingleAttention,
        'MultiAttention': MultiAttention,
        'TransformerEncoder': TransformerEncoder,
        'custom_loss': custom_loss
    }

    try:
        model = tf.keras.models.load_model(checkpoint_path, custom_objects=custom_objects)
        print(f"Loaded best model from {checkpoint_path}")
    except Exception as e:
        print(f"Error loading saved model: {str(e)}")
        print("Using current model instead...")

    # Make predictions
    train_pred = model.predict(X_train, verbose=0)
    val_pred = model.predict(X_val, verbose=0)
    test_pred = model.predict(X_test, verbose=0)

    # Convert predictions to correct shape
    train_pred_full = np.zeros_like(train_data)
    train_pred_full[seq_len:, 0] = train_pred.flatten()
    train_pred_full[:seq_len, 0] = train_data[:seq_len, 0]

    val_pred_full = np.zeros_like(val_data)
    val_pred_full[seq_len:, 0] = val_pred.flatten()
    val_pred_full[:seq_len, 0] = val_data[:seq_len, 0]

    test_pred_full = np.zeros_like(test_data)
    test_pred_full[seq_len:, 0] = test_pred.flatten()
    test_pred_full[:seq_len, 0] = test_data[:seq_len, 0]

    # Inverse transform data back to original prices
    train_actual = scaler.inverse_transform(train_data)[:, 0]
    train_predicted = scaler.inverse_transform(train_pred_full)[:, 0]

    val_actual = scaler.inverse_transform(val_data)[:, 0]
    val_predicted = scaler.inverse_transform(val_pred_full)[:, 0]

    test_actual = scaler.inverse_transform(test_data)[:, 0]
    test_predicted = scaler.inverse_transform(test_pred_full)[:, 0]

    # Calculate metrics
    train_metrics = calculate_all_metrics(train_actual[seq_len:], train_predicted[seq_len:])
    val_metrics = calculate_all_metrics(val_actual[seq_len:], val_predicted[seq_len:])
    test_metrics = calculate_all_metrics(test_actual[seq_len:], test_predicted[seq_len:])

    # In kết quả
    print('\nEvaluation metrics')
    print('Training Data - MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MAPE: {:.4f}%, R²: {:.4f}'.format(
        train_metrics['mse'], train_metrics['rmse'], train_metrics['mae'], train_metrics['mape'], 
        train_metrics['r2']))
    print('Validation Data - MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MAPE: {:.4f}%, R²: {:.4f}'.format(
        val_metrics['mse'], val_metrics['rmse'], val_metrics['mae'], val_metrics['mape'], 
        val_metrics['r2']))
    print('Test Data - MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MAPE: {:.4f}%, R²: {:.4f}'.format(
        test_metrics['mse'], test_metrics['rmse'], test_metrics['mae'], test_metrics['mape'], 
        test_metrics['r2']))
    print('Additional Test Metrics - DA: {:.2f}%, VR: {:.4f}, Theil U1: {:.4f}, Theil U2: {:.4f}'.format(
        test_metrics['da'], test_metrics['vr'], test_metrics['theil_u1'], test_metrics['theil_u2']))


    # Lưu metrics vào một file
    metrics_df = pd.DataFrame({
        'Metric': ['MSE', 'RMSE', 'MAE', 'MAPE (%)', 'DA (%)', 'VR', 'Theil U1', 'Theil U2', 'R²'],
        'Training': [train_metrics['mse'], train_metrics['rmse'], train_metrics['mae'], train_metrics['mape'], 
                    train_metrics['da'], train_metrics['vr'], train_metrics['theil_u1'], train_metrics['theil_u2'],
                    train_metrics['r2']],
        'Validation': [val_metrics['mse'], val_metrics['rmse'], val_metrics['mae'], val_metrics['mape'], 
                    val_metrics['da'], val_metrics['vr'], val_metrics['theil_u1'], val_metrics['theil_u2'],
                    val_metrics['r2']],
        'Test': [test_metrics['mse'], test_metrics['rmse'], test_metrics['mae'], test_metrics['mape'], 
                test_metrics['da'], test_metrics['vr'], test_metrics['theil_u1'], test_metrics['theil_u2'],
                test_metrics['r2']]
    })

    metrics_df.to_csv(f"{results_dir}/{ticker}_metrics.csv", index=False)



    # Delete any existing prediction CSV files for this ticker
    for f in glob.glob(f"{results_dir}/{ticker}_predictions_*.csv"):
        os.remove(f)

    # Plot model metrics
    plot_model_metrics(history, ticker)

    # Tạo biểu đồ hiệu suất trên tập test 
    plot_test_performance_comparison(
        ticker, 
        dates[len(train_data)+len(val_data):], 
        test_actual, 
        test_predicted,
        stock_category,
        test_metrics
    )
 

if __name__ == "__main__":
    
    # Tạo parser để xử lý tham số dòng lệnh
    parser = argparse.ArgumentParser(description='Stock price prediction with Transformer model')
    parser.add_argument('--ticker', type=str, help='Specific ticker to process (e.g., VCB)')
    parser.add_argument('--mode', type=str, default='test', 
                       choices=['train', 'test', 'train_and_test'], 
                       help='Mode: train (train new model), test (use saved model), or train_and_test (train then test)')
    args = parser.parse_args()
    
    # Print directory and file information
    print(f"Current directory: {os.getcwd()}")
    print(f"Full path of script: {os.path.abspath(__file__)}")
    print(f"Data directory: {os.path.abspath(data_dir)}")
    print(f"Results directory: {os.path.abspath(results_dir)}")
    
    # Create results directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)

    # Function to test a model
    def test_model(ticker_file, ticker):
        print(f"\nTesting model for {ticker}...")
        
        # Tải và tiền xử lý dữ liệu
        train_data, val_data, test_data, scaler, dates, close_price_index = load_and_preprocess_data(ticker_file)
        
        # Tạo chuỗi dữ liệu test
        X_test, y_test = prepare_sequences(test_data, seq_len, close_price_index)
        
        # Tải mô hình đã lưu
        model_path = f"{results_dir}/{ticker}best_model.keras"
        
        custom_objects = {
            'Time2Vector': Time2Vector,
            'SingleAttention': SingleAttention,
            'MultiAttention': MultiAttention,
            'TransformerEncoder': TransformerEncoder,
            'custom_loss': custom_loss
        }
        
        try:
            model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
            print(f"Loaded saved model from {model_path}")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return None
        
        # Dự đoán trên tập test
        test_pred = model.predict(X_test, verbose=0)
        
        # Chuyển đổi dự đoán sang định dạng đúng
        test_pred_full = np.zeros_like(test_data)
        test_pred_full[seq_len:, 0] = test_pred.flatten()
        test_pred_full[:seq_len, 0] = test_data[:seq_len, 0]
        
        # Chuyển đổi ngược dữ liệu về giá gốc
        test_actual = scaler.inverse_transform(test_data)[:, 0]
        test_predicted = scaler.inverse_transform(test_pred_full)[:, 0]
        
        # Tính toán các metrics
        test_metrics = calculate_all_metrics(test_actual[seq_len:], test_predicted[seq_len:])
        
        # Xác định loại cổ phiếu
        stock_category = categorize_stock(ticker)
        
        # In kết quả
        print('\nTest Evaluation Metrics:')
        print(f'MSE: {test_metrics["mse"]:.4f}, RMSE: {test_metrics["rmse"]:.4f}, MAE: {test_metrics["mae"]:.4f}, MAPE: {test_metrics["mape"]:.4f}%')
        print(f'R²: {test_metrics["r2"]:.4f}')
        print(f'DA: {test_metrics["da"]:.2f}%, VR: {test_metrics["vr"]:.4f}, Theil U1: {test_metrics["theil_u1"]:.4f}, Theil U2: {test_metrics["theil_u2"]:.4f}')
        
        # Lấy ngày test
        test_dates = dates[len(train_data) + len(val_data):]
        
        # Vẽ biểu đồ kết quả test
        plot_test_performance_comparison(
            ticker, 
            test_dates, 
            test_actual, 
            test_predicted,
            stock_category,
            test_metrics
        )
        
        # Lưu metrics test vào CSV
        metrics_df = pd.DataFrame({
            'Ticker': [ticker],
            'Category': [stock_category],
            'MSE': [test_metrics['mse']],
            'RMSE': [test_metrics['rmse']],
            'MAE': [test_metrics['mae']],
            'MAPE (%)': [test_metrics['mape']],
            'DA (%)': [test_metrics['da']],
            'VR': [test_metrics['vr']],
            'Theil U1': [test_metrics['theil_u1']],
            'Theil U2': [test_metrics['theil_u2']],
            'R²': [test_metrics['r2']]
        })
        
        metrics_df.to_csv(f"{results_dir}/{ticker}_test_metrics.csv", index=False)
        
        print(f"Completed testing for {ticker}")
        return {
            'ticker': ticker,
            'metrics': test_metrics,
            'category': stock_category
        }

    # Function to handle train and test mode
    def train_and_test_mode():
        all_results = []
        
        if args.ticker:
            # Process a specific ticker
            ticker_file = os.path.join(data_dir, f"{args.ticker}.csv")
            if os.path.exists(ticker_file):
                print(f"\n{'='*50}\nProcessing {args.ticker} in train_and_test mode\n{'='*50}")
                
                # Train model
                result = process_stock_file(ticker_file)
                print(f"Completed training for {args.ticker}")
                
                # Test model immediately after training
                test_result = test_model(ticker_file, args.ticker)
                if test_result:
                    all_results.append(test_result)
            else:
                print(f"Error: CSV file for ticker {args.ticker} not found at {ticker_file}")
        else:
            # Process all CSV files
            csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
            
            if not csv_files:
                print("WARNING: No CSV files found!")
                return
            
            for file_path in csv_files:
                ticker = os.path.splitext(os.path.basename(file_path))[0]
                print(f"\n{'='*50}\nProcessing {ticker} in train_and_test mode\n{'='*50}")
                
                # Train model
                result = process_stock_file(file_path)
                print(f"Completed training for {ticker}")
                
                # Test model immediately after training
                test_result = test_model(file_path, ticker)
                if test_result:
                    all_results.append(test_result)
        
        # Generate summary report if multiple tickers were processed
        if len(all_results) > 1:
            # Create summary dataframe
            summary_data = {
                'Ticker': [],
                'Category': [],
                'MSE': [],
                'RMSE': [],
                'MAE': [],
                'MAPE (%)': [],
                'DA (%)': [],
                'VR': [],
                'Theil U1': [],
                'Theil U2': [],
                'R²': []
                        }
            
            # Fill summary data
            for result in all_results:
                ticker = result['ticker']
                category = result['category']
                metrics = result['metrics']
                
                summary_data['Ticker'].append(ticker)
                summary_data['Category'].append(category)
                summary_data['MSE'].append(metrics['mse'])
                summary_data['RMSE'].append(metrics['rmse'])
                summary_data['MAE'].append(metrics['mae'])
                summary_data['MAPE (%)'].append(metrics['mape'])
                summary_data['DA (%)'].append(metrics['da'])
                summary_data['VR'].append(metrics['vr'])
                summary_data['Theil U1'].append(metrics['theil_u1'])
                summary_data['Theil U2'].append(metrics['theil_u2'])
                summary_data['R²'].append(metrics['r2'])
            
            # Create summary dataframe
            summary_df = pd.DataFrame(summary_data)
            
            # Calculate averages by category
            category_avg = summary_df.groupby('Category').mean(numeric_only=True)
            
            # Calculate overall average
            overall_avg = summary_df.mean(numeric_only=True)
            overall_avg_df = pd.DataFrame([overall_avg], index=['Overall Average'])
            
            # Combine with summary
            final_summary = pd.concat([summary_df, category_avg, overall_avg_df])
            
            # Save summary
            final_summary.to_csv(f"{results_dir}/train_and_test_summary.csv", index=True)
            print("\nSummary of all metrics:")
            print(final_summary)
            
            # Phân tích theo loại cổ phiếu
            category_comparison, category_pivot = compare_stock_categories(all_results)
            print("\nPerformance by Stock Category:")
            print(category_pivot)

    # Check mode and execute appropriate function
    if args.mode == 'test':
        # Test mode - sử dụng mô hình đã lưu
        if args.ticker:
            # Tìm file CSV tương ứng với mã cổ phiếu
            ticker_file = os.path.join(data_dir, f"{args.ticker}.csv")
            ticker = args.ticker
            
            if os.path.exists(ticker_file):
                print(f"Testing saved model for {ticker}")
                test_result = test_model(ticker_file, ticker)
            else:
                print(f"Error: CSV file for ticker {ticker} not found at {ticker_file}")
        else:
            # Test all tickers with saved models
            model_files = glob.glob(os.path.join(results_dir, "*best_model.keras"))
            all_test_results = []
            
            if not model_files:
                print("No saved models found!")
            else:
                for model_file in model_files:
                    # Extract ticker from filename
                    ticker = os.path.basename(model_file).replace("best_model.keras", "")
                    ticker_file = os.path.join(data_dir, f"{ticker}.csv")
                    
                    if not os.path.exists(ticker_file):
                        print(f"Error: CSV file for ticker {ticker} not found at {ticker_file}")
                        continue
                        
                    print(f"Testing for ticker: {ticker}")
                    test_result = test_model(ticker_file, ticker)
                    if test_result:
                        all_test_results.append(test_result)
                
                # Create summary of all test results
                if all_test_results:
                    summary_data = {
                        'Ticker': [],
                        'Category': [],
                        'MSE': [],
                        'RMSE': [],
                        'MAE': [],
                        'MAPE (%)': [],
                        'DA (%)': [],
                        'VR': [],
                        'Theil U1': [],
                        'Theil U2': [],
                        'R²': []
                    }
                    
                    # Fill summary data
                    for result in all_test_results:
                        ticker = result['ticker']
                        category = result['category']
                        metrics = result['metrics']
                        
                        summary_data['Ticker'].append(ticker)
                        summary_data['Category'].append(category)
                        summary_data['MSE'].append(metrics['mse'])
                        summary_data['RMSE'].append(metrics['rmse'])
                        summary_data['MAE'].append(metrics['mae'])
                        summary_data['MAPE (%)'].append(metrics['mape'])
                        summary_data['DA (%)'].append(metrics['da'])
                        summary_data['VR'].append(metrics['vr'])
                        summary_data['Theil U1'].append(metrics['theil_u1'])
                        summary_data['Theil U2'].append(metrics['theil_u2'])
                        summary_data['R²'].append(metrics['r2'])
                    
                    # Create summary dataframe
                    summary_df = pd.DataFrame(summary_data)
                    
                    # Calculate averages by category
                    category_avg = summary_df.groupby('Category').mean(numeric_only=True)
                    
                    # Calculate overall average
                    overall_avg = summary_df.mean(numeric_only=True)
                    overall_avg_df = pd.DataFrame([overall_avg], index=['Overall Average'])
                    
                    # Combine with summary
                    final_summary = pd.concat([summary_df, category_avg, overall_avg_df])
                    
                    # Save summary
                    final_summary.to_csv(f"{results_dir}/all_test_metrics_summary.csv", index=True)
                    print("\nSummary of all test metrics:")
                    print(final_summary)
                    
                    # Phân tích theo loại cổ phiếu
                    category_comparison, category_pivot = compare_stock_categories(all_test_results)
                    
                    print("\nPerformance by Stock Category:")
                    print(category_pivot)
    
    elif args.mode == 'train_and_test':
        # Chế độ train and test
        train_and_test_mode()
    
    else:
        # Training mode - original code
        if args.ticker:
            # Tìm file CSV tương ứng với mã cổ phiếu
            ticker_file = os.path.join(data_dir, f"{args.ticker}.csv")
            
            if os.path.exists(ticker_file):
                print(f"Processing single ticker: {args.ticker}")
                result = process_stock_file(ticker_file)
                print(f"Completed processing {args.ticker}")
                # Lưu kết quả đơn lẻ
                metrics_df = pd.DataFrame({
                    'Ticker': [result['ticker']],
                    'Category': [result['category']],
                    'MSE': [result['metrics']['mse']],
                    'RMSE': [result['metrics']['rmse']],
                    'MAE': [result['metrics']['mae']],
                    'MAPE (%)': [result['metrics']['mape']],
                    'DA (%)': [result['metrics']['da']],
                    'VR': [result['metrics']['vr']],
                    'Theil U1': [result['metrics']['theil_u1']],
                    'Theil U2': [result['metrics']['theil_u2']],
                    'R²': [result['metrics']['r2']]
                })
                metrics_df.to_csv(f"{results_dir}/{args.ticker}_single_result.csv", index=False)
            else:
                print(f"Error: CSV file for ticker {args.ticker} not found at {ticker_file}")
        else:
            # Xử lý tất cả các file CSV trong thư mục
            csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
            
            # Print CSV files found
            print("CSV files found:")
            for file in csv_files:
                print(f"  - {file}")
                
            if not csv_files:
                print("WARNING: No CSV files found!")
            else:
                all_results = []
                for file_path in csv_files:
                    print(f"Processing: {file_path}")
                    result = process_stock_file(file_path)
                    all_results.append(result)
                
                # Tạo báo cáo tổng hợp
                summary_data = {
                    'Ticker': [],
                    'Category': [],
                    'MSE': [],
                    'RMSE': [],
                    'MAE': [],
                    'MAPE (%)': [],
                    'DA (%)': [],
                    'VR': [],
                    'Theil U1': [],
                    'Theil U2': [],
                    'R²': []
                }
                
                # Fill summary data
                for result in all_results:
                    ticker = result['ticker']
                    category = result['category']
                    metrics = result['metrics']
                    
                    summary_data['Ticker'].append(ticker)
                    summary_data['Category'].append(category)
                    summary_data['MSE'].append(metrics['mse'])
                    summary_data['RMSE'].append(metrics['rmse'])
                    summary_data['MAE'].append(metrics['mae'])
                    summary_data['MAPE (%)'].append(metrics['mape'])
                    summary_data['DA (%)'].append(metrics['da'])
                    summary_data['VR'].append(metrics['vr'])
                    summary_data['Theil U1'].append(metrics['theil_u1'])
                    summary_data['Theil U2'].append(metrics['theil_u2'])
                    summary_data['R²'].append(metrics['r2'])
                
                # Create summary dataframe
                summary_df = pd.DataFrame(summary_data)
                
                # Calculate averages by category
                category_avg = summary_df.groupby('Category').mean(numeric_only=True)
                
                # Calculate overall average
                overall_avg = summary_df.mean(numeric_only=True)
                overall_avg_df = pd.DataFrame([overall_avg], index=['Overall Average'])
                
                # Combine with summary
                final_summary = pd.concat([summary_df, category_avg, overall_avg_df])
                
                # Save summary
                final_summary.to_csv(f"{results_dir}/all_tickers_metrics_summary.csv", index=True)
                print("\nSummary of all metrics:")
                print(final_summary)
                
                # Phân tích theo loại cổ phiếu
                category_comparison, category_pivot = compare_stock_categories(all_results)
                
                print("\nPerformance by Stock Category:")
                print(category_pivot)
