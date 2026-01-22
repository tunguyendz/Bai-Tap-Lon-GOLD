# config.py

CONFIG = {
    # Đường dẫn file dữ liệu (Nhớ đổi tên file csv của m thành gold_data.csv bỏ vào folder data)
    'data_path': 'data/gold_data.csv', 
    
    # Các tham số huấn luyện
    'lookback': 60,         # Dùng 60 ngày quá khứ để dự đoán
    'split_ratio': 0.8,     # 80% để train, 20% để test
    'epochs': 50,           # Số vòng lặp huấn luyện tối đa
    'batch_size': 32,       # Kích thước batch
    'future_days': 30,      # Dự báo 30 ngày tương lai
    'patience': 10          # Dừng sớm nếu không cải thiện sau 10 vòng
}