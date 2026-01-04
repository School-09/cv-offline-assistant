from ollama import Client

ngrok_url = "https://unfoaming-jenine-decurrently.ngrok-free.dev" 

client = Client(host=ngrok_url)

print("--- CHAT VỚI OLLAMA TỪ MÁY CÁ NHÂN ---")
print("Gõ 'quit' để thoát")

history = [] # Lưu lịch sử chat để AI nhớ ngữ cảnh

while True:
    user_input = input("\nBạn: ")
    if user_input.lower() == 'quit':
        break
    
    # Thêm câu hỏi vào lịch sử
    history.append({'role': 'user', 'content': user_input})
    
    print("Bot đang suy nghĩ...", end="", flush=True)
    
    # Gọi lên server Kaggle
    response = client.chat(model='llama3.2-vision', messages=history)
    
    bot_reply = response['message']['content']
    print(f"\rBot: {bot_reply}")
    
    # Thêm câu trả lời vào lịch sử
    history.append({'role': 'assistant', 'content': bot_reply})