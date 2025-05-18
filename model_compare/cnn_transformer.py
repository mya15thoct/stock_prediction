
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
results_dir = './results/cnn_trans'

# Create results directory if it doesn't exist
os.makedirs(results_dir, exist_ok=True)

# Model Architecture Parameters
seq_len = 30    # Độ dài chuỗi đầu vào theo bài báo
d_k = 96  # Substantially increase from 32
d_v = 96  # Substantially increase from 32
n_heads = 4  # Reduce heads for more focused attention
ff_dim = 384  # Increase from 256  
batch_size = 8
# Các lớp mô hình CNN-Trans-SPP

class TabularPositionEncoding(tf.keras.layers.Layer):
    def __init__(self, seq_len, **kwargs):
        super(TabularPositionEncoding, self).__init__(**kwargs)
        self.seq_len = seq_len

    def build(self, input_shape):
        # Không cần khởi tạo weights
        super(TabularPositionEncoding, self).build(input_shape)

    def call(self, inputs):
        # Tạo position encoding theo công thức trong bài báo (Equation 3.4)
        batch_size = tf.shape(inputs)[0]
        seq_len = self.seq_len
        
        pos_values = tf.TensorArray(tf.float32, size=seq_len)
        
        for i in range(seq_len):
            if i == 0:
                pos_values = pos_values.write(i, 0.0)
            elif i == seq_len - 1:
                pos_values = pos_values.write(i, 1.0)
            else:
                prev_val = pos_values.read(i-1)
                pos_values = pos_values.write(i, prev_val + 1.0/seq_len)
        
        pos_encoding = pos_values.stack()
        pos_encoding = tf.expand_dims(pos_encoding, axis=0)
        pos_encoding = tf.repeat(pos_encoding, repeats=batch_size, axis=0)
        pos_encoding = tf.expand_dims(pos_encoding, axis=-1)
        
        # Mở rộng thành đúng kích thước để cộng vào embedding
        feature_dim = tf.shape(inputs)[-1]
        pos_encoding = tf.tile(pos_encoding, [1, 1, feature_dim])
        
        return pos_encoding

class SingleAttention(tf.keras.layers.Layer):
    def __init__(self, d_k, d_v, **kwargs):
        super(SingleAttention, self).__init__(**kwargs)
        self.d_k = d_k
        self.d_v = d_v

    def build(self, input_shape):
        self.query = tf.keras.layers.Dense(self.d_k, 
                                         kernel_initializer='glorot_uniform',
                                         bias_initializer='glorot_uniform')
        
        self.key = tf.keras.layers.Dense(self.d_k,
                                       kernel_initializer='glorot_uniform',
                                       bias_initializer='glorot_uniform')
        
        self.value = tf.keras.layers.Dense(self.d_v,
                                         kernel_initializer='glorot_uniform',
                                         bias_initializer='glorot_uniform')
        
        super(SingleAttention, self).build(input_shape)

    def call(self, inputs):
        q = self.query(inputs[0])
        k = self.key(inputs[1])
        v = self.value(inputs[2])
        
        # Attention weights calculation
        attn_weights = tf.matmul(q, k, transpose_b=True)
        attn_weights = tf.multiply(attn_weights, 1.0 / tf.math.sqrt(tf.cast(self.d_k, dtype=tf.float32)))
        attn_weights = tf.nn.softmax(attn_weights, axis=-1)
        
        # Output
        output = tf.matmul(attn_weights, v)
        
        return output


class MultiAttention(tf.keras.layers.Layer):
    def __init__(self, d_k, d_v, n_heads, **kwargs):
        super(MultiAttention, self).__init__(**kwargs)
        self.d_k = d_k
        self.d_v = d_v
        self.n_heads = n_heads
        self.attn_heads = list()

    def build(self, input_shape):
        for n in range(self.n_heads):
            self.attn_heads.append(SingleAttention(self.d_k, self.d_v))
            
        # Linear layer để kết hợp kết quả từ tất cả các heads
        self.linear = tf.keras.layers.Dense(input_shape[0][-1],
                                          kernel_initializer='glorot_uniform',
                                          bias_initializer='glorot_uniform')
        
        super(MultiAttention, self).build(input_shape)

    def call(self, inputs):
        attn = [self.attn_heads[i](inputs) for i in range(self.n_heads)]
        concat_attn = tf.concat(attn, axis=-1)
        output = self.linear(concat_attn)
        
        return output
    
def create_cnn_trans_spp_model(seq_len=20, input_dim=5, embedding_dim=512, n_heads=4, ff_dim=320):
    """
    Tạo mô hình CNN-Trans-SPP như mô tả trong bài báo
    
    Args:
        seq_len: Độ dài chuỗi đầu vào 
        input_dim: Số đặc trưng đầu vào (OHLCV)
        embedding_dim: Kích thước embedding (mặc định là 512)
        n_heads: Số lượng heads trong multi-head attention (mặc định là 8)
        ff_dim: Kích thước của feed-forward network (mặc định là 256)
        
    Returns:
        model: Mô hình Keras đã biên dịch
    """
    # Đầu vào
    inputs = tf.keras.layers.Input(shape=(seq_len, input_dim))
    
    # 1. Conv1D Embedding - 252 kernels như trong bài báo
    cnn_embedding = tf.keras.layers.Conv1D(filters=252, kernel_size=3, padding='same', activation='relu')(inputs)
    cnn_embedding = tf.keras.layers.Dense(embedding_dim)(cnn_embedding)
     
    # 2. Position Encoding
    pos_encoding = TabularPositionEncoding(seq_len=seq_len)(cnn_embedding)
    
    # Thêm position encoding vào embedding
    embedding_with_pos = tf.keras.layers.Add()([cnn_embedding, pos_encoding])
    
    # 3. Encoder (3 blocks)
    encoder_output = embedding_with_pos
    for _ in range(3):  # 3 encoder blocks như mô tả trong bài báo
        # Multi-head attention
        attn_output = MultiAttention(d_k=32, d_v=32, n_heads=n_heads)([encoder_output, encoder_output, encoder_output])
        attn_output = tf.keras.layers.Dropout(rate=0.1)(attn_output)
        encoder_output = tf.keras.layers.Add()([encoder_output, attn_output])
        encoder_output = tf.keras.layers.LayerNormalization(epsilon=1e-6)(encoder_output)
        
        # Feed-forward network
        ff_output = tf.keras.layers.Dense(ff_dim, activation='relu')(encoder_output)
        ff_output = tf.keras.layers.Conv1D(filters=ff_dim, kernel_size=1, activation='relu')(ff_output)
        ff_output = tf.keras.layers.Conv1D(filters=embedding_dim, kernel_size=1)(ff_output)
        ff_output = tf.keras.layers.Dropout(rate=0.1)(ff_output)
        encoder_output = tf.keras.layers.Add()([encoder_output, ff_output])
        encoder_output = tf.keras.layers.LayerNormalization(epsilon=1e-6)(encoder_output)
    
    # 4. Decoder (3 blocks)
    decoder_output = embedding_with_pos
    for _ in range(3):  # 3 decoder blocks như mô tả trong bài báo
        # Self-attention
        self_attn = MultiAttention(d_k=32, d_v=32, n_heads=n_heads)([decoder_output, decoder_output, decoder_output])
        self_attn = tf.keras.layers.Dropout(rate=0.1)(self_attn)
        decoder_output = tf.keras.layers.Add()([decoder_output, self_attn])
        decoder_output = tf.keras.layers.LayerNormalization(epsilon=1e-6)(decoder_output)
        
        # Encoder-decoder attention
        enc_dec_attn = MultiAttention(d_k=32, d_v=32, n_heads=n_heads)([decoder_output, encoder_output, encoder_output])
        enc_dec_attn = tf.keras.layers.Dropout(rate=0.1)(enc_dec_attn)
        decoder_output = tf.keras.layers.Add()([decoder_output, enc_dec_attn])
        decoder_output = tf.keras.layers.LayerNormalization(epsilon=1e-6)(decoder_output)
        
        # Feed-forward network
        ff_output = tf.keras.layers.Dense(ff_dim, activation='relu')(decoder_output)
        ff_output = tf.keras.layers.Conv1D(filters=ff_dim, kernel_size=1, activation='relu')(ff_output)
        ff_output = tf.keras.layers.Conv1D(filters=embedding_dim, kernel_size=1)(ff_output)
        ff_output = tf.keras.layers.Dropout(rate=0.1)(ff_output)
        decoder_output = tf.keras.layers.Add()([decoder_output, ff_output])
        decoder_output = tf.keras.layers.LayerNormalization(epsilon=1e-6)(decoder_output)
    
    # 5. Linear layer để dự đoán (lấy kết quả từ vị trí cuối cùng)
    output = tf.keras.layers.Dense(1)(decoder_output[:, -1, :])
    
    # Tạo và biên dịch mô hình
    model = tf.keras.models.Model(inputs=inputs, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='mse',
        metrics=['mae', 'mape']
    )
    
    return model

def create_multistep_cnn_trans_spp_model(seq_len=20, input_dim=5, prediction_steps=3, embedding_dim=512, n_heads=4, ff_dim=320):
    """
    Tạo mô hình CNN-Trans-SPP cho dự báo nhiều bước
    
    Args:
        seq_len: Độ dài chuỗi đầu vào
        input_dim: Số đặc trưng đầu vào (OHLCV)
        prediction_steps: Số bước dự báo
        embedding_dim: Kích thước embedding 
        n_heads: Số heads trong multi-head attention
        ff_dim: Kích thước của feed-forward network
        
    Returns:
        model: Mô hình Keras đã biên dịch
    """
    # Đầu vào
    inputs = tf.keras.layers.Input(shape=(seq_len, input_dim))
    
    # 1. Conv1D Embedding - 252 kernels như trong bài báo
    cnn_embedding = tf.keras.layers.Conv1D(filters=252, kernel_size=3, padding='same', activation='relu')(inputs)
    cnn_embedding = tf.keras.layers.Dense(embedding_dim)(cnn_embedding)
    
    # 2. Position Encoding
    pos_encoding = TabularPositionEncoding(seq_len=seq_len)(cnn_embedding)
    
    # Thêm position encoding vào embedding
    embedding_with_pos = tf.keras.layers.Add()([cnn_embedding, pos_encoding])
    
    # 3. Encoder (3 blocks)
    encoder_output = embedding_with_pos
    for _ in range(3):
        # Multi-head attention
        attn_output = MultiAttention(d_k=32, d_v=32, n_heads=n_heads)([encoder_output, encoder_output, encoder_output])
        attn_output = tf.keras.layers.Dropout(rate=0.25)(attn_output)
        encoder_output = tf.keras.layers.Add()([encoder_output, attn_output])
        encoder_output = tf.keras.layers.LayerNormalization(epsilon=1e-6)(encoder_output)
        
        # Feed-forward network
        ff_output = tf.keras.layers.Dense(ff_dim, activation='relu')(encoder_output)
        ff_output = tf.keras.layers.Conv1D(filters=ff_dim, kernel_size=1, activation='relu')(ff_output)
        ff_output = tf.keras.layers.Conv1D(filters=embedding_dim, kernel_size=1)(ff_output)
        ff_output = tf.keras.layers.Dropout(rate=0.1)(ff_output)
        encoder_output = tf.keras.layers.Add()([encoder_output, ff_output])
        encoder_output = tf.keras.layers.LayerNormalization(epsilon=1e-6)(encoder_output)
    
    # 4. Decoder (3 blocks)
    decoder_output = embedding_with_pos
    for _ in range(3):
        # Self-attention
        self_attn = MultiAttention(d_k=32, d_v=32, n_heads=n_heads)([decoder_output, decoder_output, decoder_output])
        self_attn = tf.keras.layers.Dropout(rate=0.1)(self_attn)
        decoder_output = tf.keras.layers.Add()([decoder_output, self_attn])
        decoder_output = tf.keras.layers.LayerNormalization(epsilon=1e-6)(decoder_output)
        
        # Encoder-decoder attention
        enc_dec_attn = MultiAttention(d_k=32, d_v=32, n_heads=n_heads)([decoder_output, encoder_output, encoder_output])
        enc_dec_attn = tf.keras.layers.Dropout(rate=0.1)(enc_dec_attn)
        decoder_output = tf.keras.layers.Add()([decoder_output, enc_dec_attn])
        decoder_output = tf.keras.layers.LayerNormalization(epsilon=1e-6)(decoder_output)
        
        # Feed-forward network
        ff_output = tf.keras.layers.Dense(ff_dim, activation='relu')(decoder_output)
        ff_output = tf.keras.layers.Conv1D(filters=ff_dim, kernel_size=1, activation='relu')(ff_output)
        ff_output = tf.keras.layers.Conv1D(filters=embedding_dim, kernel_size=1)(ff_output)
        ff_output = tf.keras.layers.Dropout(rate=0.1)(ff_output)
        decoder_output = tf.keras.layers.Add()([decoder_output, ff_output])
        decoder_output = tf.keras.layers.LayerNormalization(epsilon=1e-6)(decoder_output)
    
    # 5. Lấy đặc trưng từ vị trí cuối cùng của decoder output
    features = decoder_output[:, -1, :]
    
    # 6. Tạo nhiều đầu ra cho các bước dự báo
    outputs = []
    for i in range(prediction_steps):
        output_layer = tf.keras.layers.Dense(1, name=f"output_{i}")(features)
        outputs.append(output_layer)
    
    # 7. Gộp tất cả đầu ra
    final_output = tf.keras.layers.Concatenate()(outputs)
    
    # Tạo và biên dịch mô hình
    model = tf.keras.models.Model(inputs=inputs, outputs=final_output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae', 'mape']
    )
    
    return model

def prepare_sequences_for_cnn_trans_spp(data, seq_len, multi_step=False, prediction_steps=3):
    """
    Chuẩn bị dữ liệu chuỗi cho mô hình CNN-Trans-SPP
    
    Args:
        data: Dữ liệu đã được chuẩn hóa 
        seq_len: Độ dài chuỗi đầu vào
        multi_step: Dự báo nhiều bước hay không
        prediction_steps: Số bước dự báo khi multi_step=True
        
    Returns:
        X, y: Mảng numpy đầu vào và đầu ra
    """
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        
        if not multi_step:
            # Dự báo 1 bước: lấy giá mở cửa kế tiếp (chỉ số 0)
            y.append(data[i, 0])
        else:
            # Dự báo nhiều bước: lấy giá mở cửa của nhiều ngày tiếp theo
            future_values = []
            for j in range(prediction_steps):
                if i + j < len(data):
                    future_values.append(data[i + j, 0])
                else:
                    # Nếu không đủ dữ liệu, sử dụng giá trị cuối cùng
                    future_values.append(future_values[-1] if future_values else data[i-1, 0])
            y.append(future_values)
    
    return np.array(X), np.array(y)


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
def calculate_sharpe_ratio(actual, predicted, risk_free_rate=0.0):
    """
    Tính toán Sharpe Ratio dựa trên giá thực tế và dự đoán
    
    Args:
        actual: giá thực tế
        predicted: giá dự đoán
        risk_free_rate: lãi suất phi rủi ro (mặc định là 0)
        
    Returns:
        float: Sharpe Ratio
    """
    # Tính toán lợi nhuận cho chuỗi dự đoán
    if len(actual) <= 1 or len(predicted) <= 1:
        return np.nan
    
    # Tính toán lợi nhuận hàng ngày (daily returns)
    actual_returns = np.diff(actual) / actual[:-1]
    predicted_returns = np.diff(predicted) / predicted[:-1]
    
    # Tính Sharpe Ratio: (Expected Return - Risk Free Rate) / Standard Deviation
    excess_returns = np.mean(predicted_returns) - risk_free_rate
    return_std = np.std(predicted_returns)
    
    if return_std == 0:
        return np.nan
    
    # Annualized Sharpe Ratio (assuming daily data)
    sharpe_ratio = excess_returns / return_std * np.sqrt(252)  # 252 trading days in a year
    
    return sharpe_ratio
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
    metrics_to_analyze = ['mse', 'rmse', 'mae', 'mape', 'da', 'theil_u2', 'r2', 'sharpe_ratio']
    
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
        sharpe = calculate_sharpe_ratio(np.array(all_actual), np.array(all_predicted))
        results[f'{window}d'] = {
            'metrics': metrics,
            'sharpe_ratio': sharpe,  # Thêm Sharpe Ratio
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
        print(f"  Sharpe Ratio: {sharpe:.4f}")
    
    return results

# Prepare sequences
def prepare_sequences(data, seq_len, close_price_index):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        y.append(data[i, close_price_index])  # Dùng close_price_index
    return np.array(X), np.array(y)


def plot_test_performance(ticker, test_dates, test_actual, test_predicted, stock_category, test_metrics, model_name="CNN-Trans-SPP"):
    """
    Vẽ biểu đồ kết quả dự đoán trên tập kiểm thử
    """
    plt.figure(figsize=(10,6))
    plt.title(f"Test Set Performance: {ticker} ({stock_category} stock)", fontsize=14)

    # Actual prices
    plt.plot(test_dates[seq_len:], test_actual, 'b-',
             linewidth=2, label='Actual Price')
    
    # Predicted prices
    plt.plot(test_dates[seq_len:], test_predicted, 'r--',
             linewidth=2, label=f'{model_name} Prediction')
    
    # Display metrics on the chart
    rmse = test_metrics['rmse']
    mae = test_metrics['mae']
    mape = test_metrics['mape']
    r2 = test_metrics['r2']
    
    plt.annotate(f'RMSE: {rmse:.4f}\nMAE: {mae:.4f}\nMAPE: {mape:.2f}%\nR²: {r2:.4f}', 
                xy=(0.05, 0.95), xycoords='axes fraction',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
                fontsize=10, verticalalignment='top')

    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Price', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')

    # Save
    plt.tight_layout()
    plt.savefig(f"{results_dir}/{ticker}_{model_name}_test_performance.png", dpi=300)
    plt.close()


def plot_model_metrics(history, ticker, model_name="CNN-Trans-SPP"):
    """
    Vẽ biểu đồ các metrics huấn luyện
    """
    plt.figure(figsize=(15,20))
    plt.suptitle(f"{ticker} Stock Price - {model_name} Model Metrics", fontsize=22)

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
    plt.savefig(f"{results_dir}/{ticker}_{model_name}_training_metrics.png")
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
def process_stock_file(file_path, verbose=True, use_cnn_trans_spp=True, multi_step=False, prediction_steps=3):
    """
    Xử lý file dữ liệu cổ phiếu với mô hình CNN-Trans-SPP
    """
    # Extract ticker from filename
    ticker = os.path.splitext(os.path.basename(file_path))[0]
    print(f"\n{'='*50}\nProcessing {ticker}\n{'='*50}")

    # Xác định loại cổ phiếu
    stock_category = categorize_stock(ticker)
    print(f"Loại cổ phiếu: {stock_category}")

    # Load and preprocess data
    train_data, val_data, test_data, scaler, dates, close_price_index = load_and_preprocess_data(file_path)

    # Create sequences for CNN-Trans-SPP
    if use_cnn_trans_spp:
        # Chuẩn bị dữ liệu cho CNN-Trans-SPP
        X_train, y_train = prepare_sequences_for_cnn_trans_spp(train_data, seq_len=seq_len, multi_step=multi_step, prediction_steps=prediction_steps)
        X_val, y_val = prepare_sequences_for_cnn_trans_spp(val_data, seq_len=seq_len, multi_step=multi_step, prediction_steps=prediction_steps)
        X_test, y_test = prepare_sequences_for_cnn_trans_spp(test_data, seq_len=seq_len, multi_step=multi_step, prediction_steps=prediction_steps)

        print('Training set shape', X_train.shape, y_train.shape)
        print('Validation set shape', X_val.shape, y_val.shape)
        print('Testing set shape', X_test.shape, y_test.shape)

        # Create CNN-Trans-SPP model
        if not multi_step:
            model = create_cnn_trans_spp_model(
                seq_len=seq_len, 
                input_dim=train_data.shape[1],
                embedding_dim=512,
                n_heads=6,
                ff_dim=384
            )
        else:
            model = create_multistep_cnn_trans_spp_model(
                seq_len=seq_len, 
                input_dim=train_data.shape[1],
                prediction_steps=prediction_steps,
                embedding_dim=512,
                n_heads=6,
                ff_dim=384
            )
        
        if verbose:
            model.summary()

        # Define callbacks
        checkpoint_path = f"{results_dir}/{ticker}_cnn_trans_spp_best_model.keras"
        checkpoint = tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=verbose
        )

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True,
            verbose=verbose
        )
        
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.1,
            patience=15,
            min_lr=1e-7,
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
            batch_size=24,  # Batch size từ bài báo
            epochs=50,
            callbacks=callbacks,
            validation_data=(X_val, y_val),
            verbose=1 if verbose else 0
        )
        
        # Load best model
        try:
            custom_objects = {
                'TabularPositionEncoding': TabularPositionEncoding,
                'SingleAttention': SingleAttention,
                'MultiAttention': MultiAttention
            }
            model = tf.keras.models.load_model(checkpoint_path, custom_objects=custom_objects)
            print(f"Loaded best model from {checkpoint_path}")
        except Exception as e:
            print(f"Error loading saved model: {str(e)}")
            print("Using current model instead...")
        # Make predictions
        if not multi_step:
            # Single-step predictions
            test_pred = model.predict(X_test, verbose=0)
            
            # Convert predictions to correct shape
            test_pred_full = np.zeros_like(test_data[seq_len:])
            test_pred_full[:, 0] = test_pred.flatten()
            
            # Inverse transform data back to original prices
            test_actual = scaler.inverse_transform(test_data[seq_len:])[:, 0]
            test_predicted = scaler.inverse_transform(test_pred_full)[:, 0]
            
            # Calculate metrics
            test_metrics = calculate_all_metrics(test_actual, test_predicted)
            test_sharpe = calculate_sharpe_ratio(test_actual, test_predicted)
            
            # Print results
            print('\nEvaluation metrics for CNN-Trans-SPP')
            print('Test Data - MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MAPE: {:.4f}%, R²: {:.4f}, Sharpe: {:.4f}'.format(
                test_metrics['mse'], test_metrics['rmse'], test_metrics['mae'], test_metrics['mape'], 
                test_metrics['r2'], test_sharpe))
            print('Additional Test Metrics - DA: {:.2f}%, VR: {:.4f}, Theil U1: {:.4f}, Theil U2: {:.4f}'.format(
                test_metrics['da'], test_metrics['vr'], test_metrics['theil_u1'], test_metrics['theil_u2']))
            
            # Save metrics to a file
            metrics_df = pd.DataFrame({
                'Metric': ['MSE', 'RMSE', 'MAE', 'MAPE (%)', 'DA (%)', 'VR', 'Theil U1', 'Theil U2', 'R²', 'Sharpe Ratio'],
                'CNN-Trans-SPP': [test_metrics['mse'], test_metrics['rmse'], test_metrics['mae'], test_metrics['mape'], 
                           test_metrics['da'], test_metrics['vr'], test_metrics['theil_u1'], test_metrics['theil_u2'],
                           test_metrics['r2'], test_sharpe],
            })
            
            metrics_df.to_csv(f"{results_dir}/{ticker}_cnn_trans_spp_metrics.csv", index=False)
            
            # Plot results
            plot_test_performance(
                ticker, 
                dates[len(train_data)+len(val_data):], 
                test_actual, 
                test_predicted,
                stock_category,
                test_metrics,
                "CNN-Trans-SPP"
            )
            # Plot model metrics
            plot_model_metrics(history, ticker, model_name="CNN-Trans-SPP")
            
            # Return results for further analysis
            return {
                'ticker': ticker,
                'category': stock_category,
                'metrics': test_metrics,
                'sharpe_ratio': test_sharpe,
                'history': history.history
            }
        else:
            # Multi-step prediction processing
            test_pred = model.predict(X_test, verbose=0)
            
            # Reshape predictions for multi-step output
            test_pred_reshaped = test_pred.reshape(-1, prediction_steps)
            
            # Process multi-step predictions and metrics
            # ... (code for multi-step evaluation)
            
            return {
                'ticker': ticker,
                'category': stock_category,
                'multi_step_predictions': test_pred_reshaped,
                # Additional metrics
            }
if __name__ == "__main__":
    import argparse
    
    # Tạo parser để xử lý tham số dòng lệnh
    parser = argparse.ArgumentParser(description='Stock price prediction with CNN-Trans-SPP model')
    parser.add_argument('--ticker', type=str, help='Specific ticker to process (e.g., VCB)')
    parser.add_argument('--multi_step', action='store_true', help='Perform multi-step prediction')
    parser.add_argument('--prediction_steps', type=int, default=3, help='Number of steps to predict for multi-step prediction')
    args = parser.parse_args()
    
    # Print directory and file information
    print(f"Current directory: {os.getcwd()}")
    print(f"Full path of script: {os.path.abspath(__file__)}")
    print(f"Data directory: {os.path.abspath(data_dir)}")
    print(f"Results directory: {os.path.abspath(results_dir)}")
    
    # Create results directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)
    
    # Nếu có chỉ định mã cổ phiếu cụ thể
    if args.ticker:
        # Tìm file CSV tương ứng với mã cổ phiếu
        ticker_file = os.path.join(data_dir, f"{args.ticker}.csv")
        
        if os.path.exists(ticker_file):
            print(f"Processing single ticker: {args.ticker}")
            result = process_stock_file(
                ticker_file, 
                verbose=True, 
                use_cnn_trans_spp=True,
                multi_step=args.multi_step,
                prediction_steps=args.prediction_steps
            )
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
                'R²': [result['metrics']['r2']],
                'Sharpe Ratio': [result['sharpe_ratio']]
            })
            metrics_df.to_csv(f"{results_dir}/{args.ticker}_cnn_trans_spp_result.csv", index=False)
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
                result = process_stock_file(
                    file_path, 
                    verbose=False,
                    use_cnn_trans_spp=True,
                    multi_step=args.multi_step,
                    prediction_steps=args.prediction_steps
                )
                all_results.append(result)
            
            # Tạo bảng tổng hợp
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
                'R²': [],
                'Sharpe Ratio': []
            }
            
            # Điền dữ liệu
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
                summary_data['Sharpe Ratio'].append(result['sharpe_ratio'])
            
            # Tạo DataFrame tổng hợp
            summary_df = pd.DataFrame(summary_data)
            
            # Tính trung bình theo danh mục
            category_avg = summary_df.groupby('Category').mean(numeric_only=True)
            
            # Tính trung bình tổng thể
            overall_avg = summary_df.mean(numeric_only=True)
            overall_avg_df = pd.DataFrame([overall_avg], index=['Overall Average'])
            
            # Gộp với bảng tổng hợp
            final_summary = pd.concat([summary_df, category_avg, overall_avg_df])
            
            # Lưu tổng hợp
            final_summary.to_csv(f"{results_dir}/all_tickers_cnn_trans_spp_metrics.csv", index=True)
            print("\nSummary of all metrics:")
            print(final_summary)
            
            # Tạo biểu đồ so sánh hiệu suất theo danh mục cổ phiếu
            plt.figure(figsize=(15, 8))
            metrics_to_plot = ['RMSE', 'MAE', 'MAPE (%)']
            
            category_dict = {}
            for category in summary_df['Category'].unique():
                category_dict[category] = summary_df[summary_df['Category'] == category]
            
            for i, metric in enumerate(metrics_to_plot, 1):
                plt.subplot(1, 3, i)
                
                for category, data in category_dict.items():
                    plt.bar(data['Ticker'], data[metric], label=category)
                
                plt.title(f'{metric} by Stock Category')
                plt.xlabel('Tickers')
                plt.ylabel(metric)
                plt.xticks(rotation=90)
                plt.legend()
            
            plt.tight_layout()
            plt.savefig(f"{results_dir}/cnn_trans_spp_category_performance.png")
            plt.close()
