import streamlit as st
from ollama import Client

# --- CẤU HÌNH KẾT NỐI ---
# Nếu chạy Ollama ngay trên máy thì để localhost: "http://localhost:11434"
# Nếu chạy qua Kaggle/Ngrok thì đổi thành link sau: "https://unfoaming-jenine-decurrently.ngrok-free.dev"
OLLAMA_URL = "http://localhost:11434" 
MODEL_NAME = "llama3.2"

client = Client(host=OLLAMA_URL)

# --- GIAO DIỆN (STREAMLIT) ---
st.set_page_config(page_title="Offline CV Assistant", page_icon="👁️")
st.title("👁️ Trợ lý AI cho Computer Vision (Offline)")
st.markdown("Hỗ trợ: Debug lỗi Training, Gợi ý Model, Giải thích Code.")

# --- SIDEBAR: TÙY CHỌN ---
with st.sidebar:
    st.header("Cấu hình")
    mode = st.selectbox(
        "Chế độ hỗ trợ", 
        ["Phân tích lỗi (Debug)", "Gợi ý kiến trúc Model", "Giải thích khái niệm CV"]
    )
    
    # Điều chỉnh tham số model
    temp = st.slider("Temperature (Sáng tạo)", 0.0, 1.0, 0.5)

# --- KHUNG NHẬP LIỆU ---
user_input = st.text_area("Nhập vấn đề của bạn (Log lỗi, mô tả bài toán...):", height=150)

# --- XỬ LÝ LOGIC (PROMPT ENGINEERING) ---
if st.button("Phân tích ngay"):
    if not user_input:
        st.warning("Vui lòng nhập nội dung cần hỗ trợ.")
    else:
        # 1. Tạo System Prompt chuyên biệt cho Computer Vision
        system_msg = "You are a Senior Computer Vision Engineer. Help the user with technical details."
        
        if mode == "Phân tích lỗi (Debug)":
            system_msg += " Focus on analyzing training logs, overfitting/underfitting signs, and library errors (PyTorch/OpenCV)."
        elif mode == "Gợi ý kiến trúc Model":
            system_msg += " Suggest SOTA models (YOLO, ResNet, ViT) suitable for the user's specific dataset size and constraints."
        
        # 2. Gửi request đến Ollama
        try:
            with st.spinner('AI đang suy nghĩ...'):
                response = client.chat(model=MODEL_NAME, messages=[
                    {'role': 'system', 'content': system_msg},
                    {'role': 'user', 'content': user_input},
                ], options={'temperature': temp})
                
                # 3. Hiển thị kết quả
                bot_reply = response['message']['content']
                st.success("Kết quả phân tích:")
                st.markdown(bot_reply)
                
        except Exception as e:
            st.error(f"Lỗi kết nối đến Ollama: {e}")
            st.info("Gợi ý: Kiểm tra lại xem Ngrok/Ollama đã chạy chưa?")

# --- FOOTER ---
st.markdown("---")
st.caption("Dự án tìm hiểu Ollama - Đồ án môn học CNTT")