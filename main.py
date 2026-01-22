# main.py
import numpy as np
import pandas as pd
from config import CONFIG
from utils.data_loader import load_data
from utils.preprocessing import preprocess_data
from utils.visualization import plot_predictions
from models.lstm_model import build_lstm_model
from tensorflow.keras.callbacks import EarlyStopping

def main():
    print("=== CHƯƠNG TRÌNH DỰ BÁO GIÁ VÀNG ===")
    
    # 1. Load Data
    df = load_data(CONFIG['data_path'])
    if df is None: return
    
    # 2. Preprocess
    print("\n🔄 Đang xử lý dữ liệu...")
    X_train, y_train, X_test, y_test, scaler, train_size = preprocess_data(df, CONFIG)
    
    # 3. Train Model
    print("\n🧠 Đang huấn luyện mô hình...")
    model = build_lstm_model((X_train.shape[1], 1))
    early_stop = EarlyStopping(monitor='val_loss', patience=CONFIG['patience'], restore_best_weights=True)
    model.fit(X_train, y_train, epochs=CONFIG['epochs'], batch_size=CONFIG['batch_size'], 
              validation_split=0.1, callbacks=[early_stop], verbose=1)
    
    # --- PHẦN MỚI THÊM VÀO ĐỂ GIỐNG ẢNH MẪU ---
    # 4a. Dự đoán lại trên tập Train (Để vẽ đường màu xanh lá)
    print("📊 Đang tính toán đường Train...")
    train_predict = model.predict(X_train)
    train_predict = scaler.inverse_transform(train_predict)
    
    # 4b. Dự đoán trên tập Test (Để vẽ đường màu xanh dương)
    print("📊 Đang tính toán đường Test...")
    test_predict = model.predict(X_test)
    test_predict = scaler.inverse_transform(test_predict)
    
    # 5. Dự báo tương lai
    print(f"\n🔮 Đang dự báo {CONFIG['future_days']} ngày tới...")
    last_sequence = df['Close'].values[-CONFIG['lookback']:].reshape(-1, 1)
    curr_seq = scaler.transform(last_sequence).reshape(1, CONFIG['lookback'], 1)
    future_preds = []
    
    for _ in range(CONFIG['future_days']):
        pred = model.predict(curr_seq, verbose=0)
        future_preds.append(pred[0, 0])
        curr_seq = np.append(curr_seq[:, 1:, :], [[pred[0]]], axis=1)
        
    future_preds = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1))
    
    # 6. Chuẩn bị dữ liệu vẽ
    # Xử lý Train DF
    train_df = df[:train_size].iloc[CONFIG['lookback']:].copy()
    # Cắt cho khớp độ dài (do lệch window)
    min_len_train = min(len(train_df), len(train_predict))
    train_df = train_df.iloc[:min_len_train]
    train_df['Train_Pred'] = train_predict[:min_len_train]
    
    # Xử lý Test DF
    test_df = df[train_size:].iloc[CONFIG['lookback']:].copy()
    min_len_test = min(len(test_df), len(test_predict))
    test_df = test_df.iloc[:min_len_test]
    test_df['Test_Pred'] = test_predict[:min_len_test]
    
    # Xử lý Future DF
    last_date = df['Date'].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=CONFIG['future_days'])
    future_df = pd.DataFrame({'Date': future_dates, 'Future_Price': future_preds.flatten()})
    
    # 7. Vẽ biểu đồ
    plot_predictions(df, train_df, test_df, future_df)
    
    print("\n✅ Đã lưu biểu đồ giống mẫu vào thư mục plots/")

if __name__ == "__main__":
    main()