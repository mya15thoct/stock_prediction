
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
import tensorflow as tf
import argparse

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


# Define directories
data_dir = './trainingset'
results_dir = './results/transformer_time2Vector'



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
    import numpy as np
    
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
    mae = mean_absolute_error(actual, predicted)
    mape = mean_absolute_percentage_error(actual, predicted) * 100
    rmse = np.sqrt(mse)  # Thêm RMSE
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
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'r2' : r2,
        'da': da,
        'vr': vr,
        'theil_u1': u1,
        'theil_u2': u2
    }
    
@tf.keras.utils.register_keras_serializable()

def custom_loss(y_true, y_pred):
    huber_loss = tf.keras.losses.Huber(delta=1.0)(y_true, y_pred)
    mae_loss = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)
    return 0.8 * huber_loss + 0.2 * mae_loss


def create_model():
    # Time2Vector
    time_embedding = Time2Vector(seq_len)   
    # Giữ lại các lớp Transformer
    attn_layer1 = TransformerEncoder(d_k, d_v, n_heads, ff_dim, dropout=0.1)
    attn_layer2 = TransformerEncoder(d_k, d_v, n_heads, ff_dim, dropout=0.1)

    in_seq = Input(shape=(seq_len, 5))
    
    # Time2Vector embedding - ĐÃ SỬA ĐÚNG
    time_features = time_embedding(in_seq)   
    x = Concatenate(axis=-1)([in_seq, time_features])  
    
    # XÓA DÒNG NÀY: x = in_seq  # Sử dụng trực tiếp input sequence
    
    # Bỏ các lớp CNN
    
    # Transformer layers
    x = attn_layer1((x, x, x))
    x = attn_layer2((x, x, x))

    # Phần còn lại giữ nguyên
    max_pool = GlobalMaxPooling1D()(x)
    avg_pool = GlobalAveragePooling1D()(x)
    x = Concatenate()([max_pool, avg_pool])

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
        loss=tf.keras.losses.Huber(delta=1.0),
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001,
            beta_1=0.9,
            beta_2=0.999
        ),
        metrics=['mae', 'mape']
    )
    return model

# Function to predict future values
def predict_future(model, last_sequence, scaler, n_days):
    """
    Dự đoán giá cổ phiếu trong tương lai
    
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
    
    # Tính toán biến động dựa trên dữ liệu lịch sử
    price_changes = np.diff(historical_data[:, 0])
    avg_change = np.mean(np.abs(price_changes))
    volatility = np.std(price_changes)
    
    # Giá cuối cùng từ dữ liệu lịch sử
    last_close = historical_data[-1, 0]
    
    for i in range(n_days):
        # Dự đoán bằng mô hình
        pred = model.predict(current_sequence.reshape(1, len(current_sequence), 5), verbose=0)
        
        # Chuyển đổi dự đoán về định dạng giống với dữ liệu đầu vào
        pred_df = pd.DataFrame([[pred[0][0], 0, 0, 0, 0]], columns=feature_names)
        pred_close = scaler.inverse_transform(pred_df)[0][0]
        
        # Thêm một lượng nhiễu nhỏ để tăng tính thực tế
        # Mức độ nhiễu tăng theo thời gian dự báo (càng xa tương lai càng không chắc chắn)
        noise_factor = 0.001 * (i + 1)
        noise = np.random.normal(0, volatility * noise_factor)
        pred_close += noise
        
        # Đảm bảo giá không âm
        pred_close = max(pred_close, 0)
        
        # Tạo dữ liệu khác (high, low, open, volume) dựa trên dự đoán giá đóng cửa
        # Giá mở cửa gần với giá đóng cửa ngày hôm trước
        new_open = predictions[-1] if i > 0 else last_close
        new_open = new_open * (1 + np.random.normal(0, 0.005))  # Thêm biến động 0.5%
        
        # Giá cao nhất và thấp nhất phải hợp lý so với giá mở cửa và đóng cửa
        new_high = max(new_open, pred_close) * (1 + np.random.uniform(0, 0.01))  # Cao hơn tối đa 1%
        new_low = min(new_open, pred_close) * (1 - np.random.uniform(0, 0.01))   # Thấp hơn tối đa 1%
        
        # Khối lượng giao dịch dựa trên trung bình khối lượng gần đây với biến động
        recent_volumes = historical_data[-5:, 4]  # 5 ngày gần nhất
        avg_volume = np.mean(recent_volumes)
        new_volume = avg_volume * (1 + np.random.normal(0, 0.1))  # Biến động 10%
        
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
    st = fig.suptitle(f"{ticker} Stock Price Prediction - Transformer + Time2Vector Model", fontsize=22)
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
    plt.savefig(f"{results_dir}/{ticker}_transformer_time2Vector_prediction_results.png")
    plt.close()

# Plot model metrics
def plot_model_metrics(history, ticker):
    plt.figure(figsize=(15,20))
    plt.suptitle(f"{ticker} Stock Price - Transformer + Time2Vector Model Metrics", fontsize=22)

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
    plt.savefig(f"{results_dir}/{ticker}_transformer_time2Vector_training_metrics.png")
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
    plt.savefig(f"{results_dir}/{ticker}_transformer_time2Vector_future_{days}days.png")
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
    plt.savefig(f"{results_dir}/{ticker}_Baseline_combined_forecasts.png")
    plt.close()


# Main function to process each stock file
def process_stock_file(file_path,mode='both', verbose=True):
    # Extract ticker from filename
    ticker = os.path.splitext(os.path.basename(file_path))[0]
    print(f"\n{'='*50}\nProcessing {ticker}\n{'='*50}")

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
    print(X_train[0], y_train[0])

    # Create model
    model = create_model()
    if verbose:
        model.summary()

    # Define callbacks
    checkpoint_path = f"{results_dir}/_transformer_time2Vector_best_model.keras"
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
    # Cải thiện callbacks trong hàm process_stock_file
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,  # Giảm nhẹ hơn so với 0.5
        patience=3,  # Giảm patience xuống để phản ứng nhanh hơn
        min_lr=1e-6,
        verbose=verbose
    )

    # Thêm học tập theo lịch trình
    lr_schedule = tf.keras.callbacks.LearningRateScheduler(
        lambda epoch: 0.001 * 0.85 ** epoch if epoch > 5 else 0.001
    )

    callbacks = [
        checkpoint,
        early_stopping,
        reduce_lr,
        # Uncomment dòng dưới đây nếu muốn sử dụng lr_schedule thay vì ReduceLROnPlateau
        # lr_schedule
    ]

    # Tăng số lượng epochs tối đa
    history = model.fit(
        X_train, y_train,
        batch_size=batch_size,
        epochs=50,  # Tăng từ 25 lên 50
        callbacks=callbacks,
        validation_data=(X_val, y_val),
        verbose=1 if verbose else 0
    )
    # Load best model
    custom_objects = {
        'Time2Vector': Time2Vector,
        'SingleAttention': SingleAttention,
        'MultiAttention': MultiAttention,
        'TransformerEncoder': TransformerEncoder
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


    # Additional metrics for test data

    train_metrics = calculate_all_metrics(train_actual[seq_len:], train_predicted[seq_len:])
    val_metrics = calculate_all_metrics(val_actual[seq_len:], val_predicted[seq_len:])
    test_metrics = calculate_all_metrics(test_actual[seq_len:], test_predicted[seq_len:])

    # In kết quả
    print('\nEvaluation metrics')
    print('Training Data - MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MAPE: {:.4f}%, R²: {:.4f}'.format(
        train_metrics['mse'], train_metrics['rmse'], train_metrics['mae'], train_metrics['mape'], train_metrics['r2']))
    print('Validation Data - MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MAPE: {:.4f}%, R²: {:.4f}'.format(
        val_metrics['mse'], val_metrics['rmse'], val_metrics['mae'], val_metrics['mape'], val_metrics['r2']))
    print('Test Data - MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MAPE: {:.4f}%, R²: {:.4f}'.format(
        test_metrics['mse'], test_metrics['rmse'], test_metrics['mae'], test_metrics['mape'], test_metrics['r2']))
    print('Additional Test Metrics - DA: {:.2f}%, VR: {:.4f}, Theil U1: {:.4f}, Theil U2: {:.4f}'.format(
        test_metrics['da'], test_metrics['vr'], test_metrics['theil_u1'], test_metrics['theil_u2']))
    # Lưu metrics vào một file
    metrics_df = pd.DataFrame({
        'Metric': ['MSE', 'RMSE', 'MAE', 'MAPE (%)', 'R²', 'DA (%)', 'VR', 'Theil U1', 'Theil U2'],
        'Training': [train_metrics['mse'], train_metrics['rmse'], train_metrics['mae'], train_metrics['mape'],
                    train_metrics['r2'], train_metrics['da'], train_metrics['vr'], train_metrics['theil_u1'], train_metrics['theil_u2']],
        'Validation': [val_metrics['mse'], val_metrics['rmse'], val_metrics['mae'], val_metrics['mape'],
                    train_metrics['r2'], val_metrics['da'], val_metrics['vr'], val_metrics['theil_u1'], val_metrics['theil_u2']],
        'Test': [test_metrics['mse'], test_metrics['rmse'], test_metrics['mae'], test_metrics['mape'],
                test_metrics['r2'], test_metrics['da'], test_metrics['vr'], test_metrics['theil_u1'], test_metrics['theil_u2']]
    })

    metrics_df.to_csv(f"{results_dir}/{ticker}_transformer_time2Vector_metrics.csv", index=False)

    # Get last sequence from test data
    last_sequence = X_test[-1]

    # Predict for different time horizons
    predictions_7d = predict_future(model, last_sequence, scaler, 7)
    predictions_30d = predict_future(model, last_sequence, scaler, 30)
    predictions_90d = predict_future(model, last_sequence, scaler, 90)

    # Create future dates
    last_date = dates.iloc[-1]
    future_dates_7d = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=7)
    future_dates_30d = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30)
    future_dates_90d = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=90)

    # Plot historical data
    historical_dates = dates[-60:]
    historical_prices = scaler.inverse_transform(test_data)[-60:, 0]

    # Print predictions
    print("\nHistorical data:", historical_prices)
    print("\n7-day predictions:", predictions_7d)
    print("\n30-day predictions:", predictions_30d)
    print("\n90-day predictions:", predictions_90d)


    # Delete any existing prediction CSV files for this ticker
    for f in glob.glob(f"{results_dir}/{ticker}_transformer_time2Vector_predictions_*.csv"):
        os.remove(f)

    plot_model_metrics(history, ticker)
    # Plot combined forecasts
    plot_combined_forecasts(
        historical_dates,
        historical_prices,
        future_dates_7d,
        predictions_7d,
        future_dates_30d,
        predictions_30d,
        future_dates_90d,
        predictions_90d,
        ticker
    )

    prediction_df = pd.DataFrame({
        'Date': pd.concat([
            pd.Series(future_dates_7d),
            pd.Series(future_dates_30d),
            pd.Series(future_dates_90d)
        ]),
        'Value': np.concatenate([predictions_7d, predictions_30d, predictions_90d]),
        'Type': ['7d']*len(predictions_7d) + ['30d']*len(predictions_30d) + ['90d']*len(predictions_90d)
    })
    prediction_df.to_csv(f"{results_dir}/{ticker}_transformer_time2Vector_all_predictions.csv", index=False)
    return {
        'ticker': ticker,
        'metrics': test_metrics  # Trả về metrics của test set
    }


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


# Define directories
data_dir = './trainingset'
results_dir = './results/transformer_time2Vector'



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
    import numpy as np
    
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
    mae = mean_absolute_error(actual, predicted)
    mape = mean_absolute_percentage_error(actual, predicted) * 100
    rmse = np.sqrt(mse)  # Thêm RMSE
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
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'r2' : r2,
        'da': da,
        'vr': vr,
        'theil_u1': u1,
        'theil_u2': u2
    }
    
@tf.keras.utils.register_keras_serializable()

def custom_loss(y_true, y_pred):
    huber_loss = tf.keras.losses.Huber(delta=1.0)(y_true, y_pred)
    mae_loss = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)
    return 0.8 * huber_loss + 0.2 * mae_loss


def create_model():
    # Time2Vector
    time_embedding = Time2Vector(seq_len)   
    # Giữ lại các lớp Transformer
    attn_layer1 = TransformerEncoder(d_k, d_v, n_heads, ff_dim, dropout=0.1)
    attn_layer2 = TransformerEncoder(d_k, d_v, n_heads, ff_dim, dropout=0.1)

    in_seq = Input(shape=(seq_len, 5))
    
    # Time2Vector embedding - ĐÃ SỬA ĐÚNG
    time_features = time_embedding(in_seq)   
    x = Concatenate(axis=-1)([in_seq, time_features])  
    
    # XÓA DÒNG NÀY: x = in_seq  # Sử dụng trực tiếp input sequence
    
    # Bỏ các lớp CNN
    
    # Transformer layers
    x = attn_layer1((x, x, x))
    x = attn_layer2((x, x, x))

    # Phần còn lại giữ nguyên
    max_pool = GlobalMaxPooling1D()(x)
    avg_pool = GlobalAveragePooling1D()(x)
    x = Concatenate()([max_pool, avg_pool])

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
        loss=tf.keras.losses.Huber(delta=1.0),
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001,
            beta_1=0.9,
            beta_2=0.999
        ),
        metrics=['mae', 'mape']
    )
    return model

# Function to predict future values
def predict_future(model, last_sequence, scaler, n_days):
    """
    Dự đoán giá cổ phiếu trong tương lai
    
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
    
    # Tính toán biến động dựa trên dữ liệu lịch sử
    price_changes = np.diff(historical_data[:, 0])
    avg_change = np.mean(np.abs(price_changes))
    volatility = np.std(price_changes)
    
    # Giá cuối cùng từ dữ liệu lịch sử
    last_close = historical_data[-1, 0]
    
    for i in range(n_days):
        # Dự đoán bằng mô hình
        pred = model.predict(current_sequence.reshape(1, len(current_sequence), 5), verbose=0)
        
        # Chuyển đổi dự đoán về định dạng giống với dữ liệu đầu vào
        pred_df = pd.DataFrame([[pred[0][0], 0, 0, 0, 0]], columns=feature_names)
        pred_close = scaler.inverse_transform(pred_df)[0][0]
        
        # Thêm một lượng nhiễu nhỏ để tăng tính thực tế
        # Mức độ nhiễu tăng theo thời gian dự báo (càng xa tương lai càng không chắc chắn)
        noise_factor = 0.001 * (i + 1)
        noise = np.random.normal(0, volatility * noise_factor)
        pred_close += noise
        
        # Đảm bảo giá không âm
        pred_close = max(pred_close, 0)
        
        # Tạo dữ liệu khác (high, low, open, volume) dựa trên dự đoán giá đóng cửa
        # Giá mở cửa gần với giá đóng cửa ngày hôm trước
        new_open = predictions[-1] if i > 0 else last_close
        new_open = new_open * (1 + np.random.normal(0, 0.005))  # Thêm biến động 0.5%
        
        # Giá cao nhất và thấp nhất phải hợp lý so với giá mở cửa và đóng cửa
        new_high = max(new_open, pred_close) * (1 + np.random.uniform(0, 0.01))  # Cao hơn tối đa 1%
        new_low = min(new_open, pred_close) * (1 - np.random.uniform(0, 0.01))   # Thấp hơn tối đa 1%
        
        # Khối lượng giao dịch dựa trên trung bình khối lượng gần đây với biến động
        recent_volumes = historical_data[-5:, 4]  # 5 ngày gần nhất
        avg_volume = np.mean(recent_volumes)
        new_volume = avg_volume * (1 + np.random.normal(0, 0.1))  # Biến động 10%
        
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
    st = fig.suptitle(f"{ticker} Stock Price Prediction - Transformer + Time2Vector Model", fontsize=22)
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
    plt.savefig(f"{results_dir}/{ticker}_transformer_time2Vector_prediction_results.png")
    plt.close()

# Plot model metrics
def plot_model_metrics(history, ticker):
    plt.figure(figsize=(15,20))
    plt.suptitle(f"{ticker} Stock Price - Transformer + Time2Vector Model Metrics", fontsize=22)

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
    plt.savefig(f"{results_dir}/{ticker}_transformer_time2Vector_training_metrics.png")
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
    plt.savefig(f"{results_dir}/{ticker}_transformer_time2Vector_future_{days}days.png")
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
    plt.savefig(f"{results_dir}/{ticker}_Baseline_combined_forecasts.png")
    plt.close()


# Main function to process each stock file
def process_stock_file(file_path, verbose=True):
    # Extract ticker from filename
    ticker = os.path.splitext(os.path.basename(file_path))[0]
    print(f"\n{'='*50}\nProcessing {ticker}\n{'='*50}")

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
    print(X_train[0], y_train[0])

    # Create model
    model = create_model()
    if verbose:
        model.summary()

    # Define callbacks
    checkpoint_path = f"{results_dir}/_transformer_time2Vector_best_model.keras"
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
    # Cải thiện callbacks trong hàm process_stock_file
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,  # Giảm nhẹ hơn so với 0.5
        patience=3,  # Giảm patience xuống để phản ứng nhanh hơn
        min_lr=1e-6,
        verbose=verbose
    )

    # Thêm học tập theo lịch trình
    lr_schedule = tf.keras.callbacks.LearningRateScheduler(
        lambda epoch: 0.001 * 0.85 ** epoch if epoch > 5 else 0.001
    )

    callbacks = [
        checkpoint,
        early_stopping,
        reduce_lr,
        # Uncomment dòng dưới đây nếu muốn sử dụng lr_schedule thay vì ReduceLROnPlateau
        # lr_schedule
    ]

    # Tăng số lượng epochs tối đa
    history = model.fit(
        X_train, y_train,
        batch_size=batch_size,
        epochs=50,  # Tăng từ 25 lên 50
        callbacks=callbacks,
        validation_data=(X_val, y_val),
        verbose=1 if verbose else 0
    )
    # Load best model
    custom_objects = {
        'Time2Vector': Time2Vector,
        'SingleAttention': SingleAttention,
        'MultiAttention': MultiAttention,
        'TransformerEncoder': TransformerEncoder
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


    # Additional metrics for test data

    train_metrics = calculate_all_metrics(train_actual[seq_len:], train_predicted[seq_len:])
    val_metrics = calculate_all_metrics(val_actual[seq_len:], val_predicted[seq_len:])
    test_metrics = calculate_all_metrics(test_actual[seq_len:], test_predicted[seq_len:])

    # In kết quả
    print('\nEvaluation metrics')
    print('Training Data - MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MAPE: {:.4f}%, R²: {:.4f}'.format(
        train_metrics['mse'], train_metrics['rmse'], train_metrics['mae'], train_metrics['mape'], train_metrics['r2']))
    print('Validation Data - MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MAPE: {:.4f}%, R²: {:.4f}'.format(
        val_metrics['mse'], val_metrics['rmse'], val_metrics['mae'], val_metrics['mape'], val_metrics['r2']))
    print('Test Data - MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MAPE: {:.4f}%, R²: {:.4f}'.format(
        test_metrics['mse'], test_metrics['rmse'], test_metrics['mae'], test_metrics['mape'], test_metrics['r2']))
    print('Additional Test Metrics - DA: {:.2f}%, VR: {:.4f}, Theil U1: {:.4f}, Theil U2: {:.4f}'.format(
        test_metrics['da'], test_metrics['vr'], test_metrics['theil_u1'], test_metrics['theil_u2']))
    # Lưu metrics vào một file
    metrics_df = pd.DataFrame({
        'Metric': ['MSE', 'RMSE', 'MAE', 'MAPE (%)', 'R²', 'DA (%)', 'VR', 'Theil U1', 'Theil U2'],
        'Training': [train_metrics['mse'], train_metrics['rmse'], train_metrics['mae'], train_metrics['mape'],
                    train_metrics['r2'], train_metrics['da'], train_metrics['vr'], train_metrics['theil_u1'], train_metrics['theil_u2']],
        'Validation': [val_metrics['mse'], val_metrics['rmse'], val_metrics['mae'], val_metrics['mape'],
                    train_metrics['r2'], val_metrics['da'], val_metrics['vr'], val_metrics['theil_u1'], val_metrics['theil_u2']],
        'Test': [test_metrics['mse'], test_metrics['rmse'], test_metrics['mae'], test_metrics['mape'],
                test_metrics['r2'], test_metrics['da'], test_metrics['vr'], test_metrics['theil_u1'], test_metrics['theil_u2']]
    })

    metrics_df.to_csv(f"{results_dir}/{ticker}_transformer_time2Vector_metrics.csv", index=False)

    # Get last sequence from test data
    last_sequence = X_test[-1]

    # Predict for different time horizons
    predictions_7d = predict_future(model, last_sequence, scaler, 7)
    predictions_30d = predict_future(model, last_sequence, scaler, 30)
    predictions_90d = predict_future(model, last_sequence, scaler, 90)

    # Create future dates
    last_date = dates.iloc[-1]
    future_dates_7d = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=7)
    future_dates_30d = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30)
    future_dates_90d = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=90)

    # Plot historical data
    historical_dates = dates[-60:]
    historical_prices = scaler.inverse_transform(test_data)[-60:, 0]

    # Print predictions
    print("\nHistorical data:", historical_prices)
    print("\n7-day predictions:", predictions_7d)
    print("\n30-day predictions:", predictions_30d)
    print("\n90-day predictions:", predictions_90d)


    # Delete any existing prediction CSV files for this ticker
    for f in glob.glob(f"{results_dir}/{ticker}_transformer_time2Vector_predictions_*.csv"):
        os.remove(f)

    plot_model_metrics(history, ticker)
    # Plot combined forecasts
    plot_combined_forecasts(
        historical_dates,
        historical_prices,
        future_dates_7d,
        predictions_7d,
        future_dates_30d,
        predictions_30d,
        future_dates_90d,
        predictions_90d,
        ticker
    )

    prediction_df = pd.DataFrame({
        'Date': pd.concat([
            pd.Series(future_dates_7d),
            pd.Series(future_dates_30d),
            pd.Series(future_dates_90d)
        ]),
        'Value': np.concatenate([predictions_7d, predictions_30d, predictions_90d]),
        'Type': ['7d']*len(predictions_7d) + ['30d']*len(predictions_30d) + ['90d']*len(predictions_90d)
    })
    prediction_df.to_csv(f"{results_dir}/{ticker}_transformer_time2Vector_all_predictions.csv", index=False)
    return {
        'ticker': ticker,
        'metrics': test_metrics  # Trả về metrics của test set
    }

if __name__ == "__main__":
    # Thêm argument parser
    parser = argparse.ArgumentParser(description='Stock Price Prediction with Transformer and Time2Vector')
    parser.add_argument('--ticker', type=str, help='Mã cổ phiếu cụ thể để train và test (nếu không có sẽ xử lý tất cả các file)')
    parser.add_argument('--data_dir', type=str, default='./trainingset', help='Thư mục chứa dữ liệu')
    parser.add_argument('--results_dir', type=str, default='./results/transformer_time2Vector', help='Thư mục chứa kết quả')
    
    args = parser.parse_args()
    
    # Cập nhật đường dẫn nếu có argument
    if args.data_dir:
        data_dir = args.data_dir
    if args.results_dir:
        results_dir = args.results_dir
    
    # Print directory and file information
    print(f"Current directory: {os.getcwd()}")
    print(f"Full path of script: {os.path.abspath(__file__)}")
    print(f"Data directory: {os.path.abspath(data_dir)}")
    print(f"Results directory: {os.path.abspath(results_dir)}")
    
    # Tạo thư mục kết quả nếu chưa tồn tại
    os.makedirs(results_dir, exist_ok=True)
    
    # Tìm các file CSV dựa vào ticker hoặc lấy tất cả
    if args.ticker:
        # Nếu chỉ định mã cụ thể
        csv_files = glob.glob(os.path.join(data_dir, f"{args.ticker}.csv"))
        if not csv_files:
            print(f"Không tìm thấy file nào cho mã {args.ticker}")
            exit(1)
    else:
        # Nếu không chỉ định, lấy tất cả file CSV
        csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    # Print CSV files found
    print("CSV files found:")
    for file in csv_files:
        print(f"  - {file}")
    
    # Process each file and collect results
    if not csv_files:
        print("WARNING: No CSV files found!")
    else:
        all_results = []
        for file_path in csv_files:
            print(f"Processing: {file_path}")
            result = process_stock_file(file_path)
            all_results.append(result)
        
        # Chỉ tạo bảng tổng hợp khi có nhiều hơn 1 file
        if len(all_results) > 1:
            # Create summary dataframe
            summary_data = {
                'Ticker': [],
                'MSE': [],
                'RMSE': [],
                'MAE': [],
                'MAPE (%)': [],
                'R²': [],
                'DA (%)': [],
                'VR': [],
                'Theil U1': [],
                'Theil U2': []
            }

            # Fill summary data
            for result in all_results:
                ticker = result['ticker']
                metrics = result['metrics']
                
                summary_data['Ticker'].append(ticker)
                summary_data['MSE'].append(metrics['mse'])
                summary_data['RMSE'].append(metrics['rmse']) 
                summary_data['MAE'].append(metrics['mae'])
                summary_data['MAPE (%)'].append(metrics['mape'])
                summary_data['R²'].append(metrics['r2'])
                summary_data['DA (%)'].append(metrics['da'])
                summary_data['VR'].append(metrics['vr'])
                summary_data['Theil U1'].append(metrics['theil_u1'])
                summary_data['Theil U2'].append(metrics['theil_u2'])
                
            # Create summary dataframe
            summary_df = pd.DataFrame(summary_data)
            
            # Calculate averages
            avg_row = summary_df.mean(numeric_only=True)
            avg_row_df = pd.DataFrame([avg_row], index=['Average'])
            
            # Combine with summary
            final_summary = pd.concat([summary_df, avg_row_df])
            
            # Save summary
            final_summary.to_csv(f"{results_dir}/_transformer_time2Vector_all_tickers_metrics_summary.csv", index=True)
            print("\nSummary of all metrics:")
            print(final_summary)