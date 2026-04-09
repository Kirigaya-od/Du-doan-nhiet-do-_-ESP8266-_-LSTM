import streamlit as st
import pandas as pd
import numpy as np
import boto3
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
# streamlit run c:\Users\ADMIN\Downloads\connect_device_package\app_predict\app.py

# --- CẤU HÌNH TRANG ---
st.set_page_config(page_title="Hệ thống Dự báo Thời tiết AI", page_icon="🌡️")

# --- 1. KẾT NỐI DYNAMODB ---
@st.cache_data(ttl=60)
def get_data_from_db():
    # Sử dụng st.secrets để đọc thông tin bảo mật
    dynamodb = boto3.resource(
        'dynamodb',
        region_name='eu-north-1',
        aws_access_key_id=st.secrets["aws_access_key_id"],
        aws_secret_access_key=st.secrets["aws_secret_access_key"]
    )
    table = dynamodb.Table('ESP32_DHT11_Data') 
    response = table.scan()
    df = pd.DataFrame(response['Items'])
    
    # Tiền xử lý: Ép kiểu và lọc rác [cite: 37]
    df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce')
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['temperature'])
    df = df[df['temperature'] > 15] # Loại bỏ giá trị 0.8 hoặc nhiễu
    df = df.sort_values('timestamp')
    return df

# --- 2. HÀM DỰ BÁO CHÍNH ---
def make_prediction(df):
    look_back = 10
    if len(df) < look_back:
        return None, None

    # Chuẩn hóa dữ liệu tương tự lúc train [cite: 38]
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df['temperature'].values.reshape(-1, 1))
    
    # Lấy 10 điểm cuối cùng để làm đầu vào dự báo
    input_window = scaled_data[-look_back:] 
    input_window = np.reshape(input_window, (1, look_back, 1)) 
    
    try:
        # Tải mô hình đã lưu
        model = load_model('my_model.keras')
        # Dự báo
        prediction_scaled = model.predict(input_window)
        # Chuyển về độ C
        prediction_celsius = scaler.inverse_transform(prediction_scaled)
        return prediction_celsius[0][0], df['temperature'].iloc[-1]
    except Exception as e:
        st.error(f"Lỗi khi load mô hình: {e}")
        return None, None

# --- GIAO DIỆN WEB ---
st.title("🌡️ Dự báo Nhiệt độ Thời gian thực (LSTM)")
st.write("Dữ liệu được cập nhật từ cảm biến ESP32 qua DynamoDB")

# Lấy dữ liệu và thực hiện dự báo
data = get_data_from_db()
predicted_temp, current_temp = make_prediction(data)

if predicted_temp is not None:
    # --- LOGIC THÔNG BÁO THÔNG MINH ---
    def get_recommendation(temp):
        if temp >= 32:
            return "🥵 Nóng quá rồi! Bạn nên bật máy lạnh đi thôi.", "error"
        elif temp <= 22:
            return "🥶 Lạnh quá! Đắp thêm mền hoặc mặc áo khoác nhé.", "info"
        else:
            return "🍃 Thời tiết đang rất dễ chịu, thích hợp để đi dạo phố đó!", "success"

    msg, status = get_recommendation(predicted_temp)

    # --- HIỂN THỊ CHỈ SỐ ---
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Nhiệt độ hiện tại", value=f"{current_temp:.1f} °C")
        st.metric(label="Dự báo phút tới", value=f"{predicted_temp:.1f} °C", 
                  delta=f"{predicted_temp - current_temp:.2f} °C")
    
    with col2:
        st.write("### Khuyến nghị AI:")
        if status == "error": st.error(msg)
        elif status == "info": st.info(msg)
        else: st.success(msg)

    # Biểu đồ
    st.subheader("Diễn biến nhiệt độ gần đây")
    st.line_chart(data['temperature'].tail(20))
else:
    st.warning("Đang chờ cảm biến gửi đủ 10 dữ liệu đầu tiên để bắt đầu dự báo...")

if st.button("Cập nhật ngay"):
    st.rerun()