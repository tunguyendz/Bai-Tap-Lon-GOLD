# utils/data_loader.py
import pandas as pd
import numpy as np

def load_data(file_path):
    print(f"📥 Đang tải dữ liệu từ: {file_path}")
    try:
        # Đọc file CSV
        df = pd.read_csv(file_path)
        print(df.head())
        # --- XỬ LÝ DỮ LIỆU ---
        # 1. Đổi tên cột tiếng Việt sang tiếng Anh cho dễ code
        # (Dựa trên ảnh m gửi: Ngày, Lần cuối, Mở, Cao, Thấp...)
        rename_map = {
            'Ngày': 'Date', 
            'Lần cuối': 'Close',
            'Mở': 'Open',
            'Cao': 'High',
            'Thấp': 'Low'
        }
        df = df.rename(columns=rename_map)
        
        # 2. Xử lý cột Date (Chuyển từ string sang datetime)
        # format='%d/%m/%Y' vì trong ảnh m là ngày/tháng/năm (vd: 01/01/2026)
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
        
        # 3. Xử lý cột Close (Giá tiền)
        # Loại bỏ dấu phẩy (vd: 4,871.01 -> 4871.01) và chuyển sang số thực
        if df['Close'].dtype == object:
            df['Close'] = df['Close'].astype(str).str.replace(',', '')
            df['Close'] = pd.to_numeric(df['Close'])
            
        # 4. Sắp xếp dữ liệu từ Quá khứ -> Hiện tại (Rất quan trọng)
        df = df.sort_values('Date').reset_index(drop=True)
        
        print(f"✅ Đã tải thành công {len(df)} dòng dữ liệu.")
        print(f"   Dữ liệu từ {df['Date'].iloc[0].date()} đến {df['Date'].iloc[-1].date()}")
        
        return df[['Date', 'Close']] # Chỉ lấy 2 cột cần thiết
        
    except Exception as e:
        print(f"❌ Lỗi khi đọc file: {e}")
        print("Mẹo: Kiểm tra lại đường dẫn file hoặc tên cột trong file CSV.")
        return None