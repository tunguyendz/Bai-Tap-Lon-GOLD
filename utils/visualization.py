# utils/visualization.py
import matplotlib.pyplot as plt
import pandas as pd
import os

if not os.path.exists('plots'):
    os.makedirs('plots')

def plot_original(df):
    plt.figure(figsize=(15, 6))
    plt.plot(df['Date'], df['Close'], label='Giá thực tế', color='red')
    plt.savefig('plots/bieu_do_goc.png')
    plt.close()

def plot_predictions(full_df, train_df, test_df, future_df):
    """Vẽ biểu đồ phong cách chuyên nghiệp giống mẫu"""
    plt.figure(figsize=(18, 8))
    
    # 1. Vẽ đường nền GIÁ THỰC TẾ (Màu Đỏ - Red)
    # Vẽ toàn bộ dữ liệu từ đầu đến cuối
    plt.plot(full_df['Date'], full_df['Close'], label='Giá thực tế', color='red', linewidth=1.5, alpha=0.7)
    
    # 2. Vẽ đường dự đoán TRAIN (Màu Xanh Lá - Green)
    plt.plot(train_df['Date'], train_df['Train_Pred'], label='Dự đoán Train', color='green', linewidth=1.5)
    
    # 3. Vẽ đường dự đoán TEST (Màu Xanh Dương - Blue)
    plt.plot(test_df['Date'], test_df['Test_Pred'], label='Dự đoán Test', color='blue', linewidth=2)
    
    # 4. Vẽ đường TƯƠNG LAI (Màu Tím - Purple, nét đứt)
    # Mẹo: Nối điểm cuối cùng của thực tế với điểm đầu tiên của dự báo cho liền mạch
    last_real_date = full_df['Date'].iloc[-1]
    last_real_price = full_df['Close'].iloc[-1]
    
    # Thêm điểm nối vào đầu dữ liệu tương lai để vẽ cho liền
    future_dates = [last_real_date] + list(future_df['Date'])
    future_prices = [last_real_price] + list(future_df['Future_Price'])
    
    plt.plot(future_dates, future_prices, label='Dự báo 30 ngày tới', color='purple', linestyle='--', linewidth=2.5)
    
    # Trang trí biểu đồ
    plt.title('SO SÁNH GIÁ THỰC TẾ, DỰ ĐOÁN VÀ TƯƠNG LAI', fontsize=16, fontweight='bold')
    plt.xlabel('Thời gian', fontsize=12)
    plt.ylabel('Giá đóng cửa (USD)', fontsize=12)
    plt.legend(fontsize=12, loc='best')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Lưu và hiển thị
    save_path = 'plots/ket_qua_full_mau.png'
    plt.savefig(save_path)
    print(f"📈 Đã lưu biểu đồ vào: {save_path}")
    plt.show()