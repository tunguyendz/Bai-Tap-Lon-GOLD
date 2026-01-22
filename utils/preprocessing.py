# utils/preprocessing.py
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def create_sequences(dataset, look_back=1):
    """Hàm tạo cửa sổ trượt (Sliding Window)"""
    X, Y = [], []
    for i in range(len(dataset) - look_back):
        X.append(dataset[i:(i + look_back), 0])
        Y.append(dataset[i + look_back, 0])
    return np.array(X), np.array(Y)

def preprocess_data(df, config):
    # Lấy dữ liệu giá
    data = df['Close'].values.reshape(-1, 1)
    
    # Chuẩn hóa dữ liệu về khoảng [0, 1]
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    # Chia tập Train và Test
    train_size = int(len(scaled_data) * config['split_ratio'])
    train_data = scaled_data[:train_size]
    test_data = scaled_data[train_size - config['lookback']:] # Lấy dư phần lookback để nối
    
    # Tạo sequences
    X_train, y_train = create_sequences(train_data, config['lookback'])
    X_test, y_test = create_sequences(test_data, config['lookback'])
    
    # Reshape để đưa vào LSTM [Samples, Time Steps, Features]
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
    
    return X_train, y_train, X_test, y_test, scaler, train_size