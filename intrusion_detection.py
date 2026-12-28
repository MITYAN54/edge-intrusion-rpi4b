import cv2
from ultralytics import YOLO
import requests
from picamera2 import Picamera2
import time

# Cấu hình Telegram Bot (Bạn có thể thay token và chat_id vào đây)
TELEGRAM_TOKEN = "8929567931:AAGyNFjMSPxpAE0ZhfZam4pGDaJD5CRBwkA"
TELEGRAM_CHAT_ID = "8818213898"

def send_telegram_alert(image_path, message):
    if TELEGRAM_TOKEN == "YOUR_BOT_TOKEN":
        print("[Info] Telegram chưa được cấu hình, bỏ qua gửi tin nhắn.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    with open(image_path, "rb") as photo:
        payload = {"chat_id": TELEGRAM_CHAT_ID, "caption": message}
        files = {"photo": photo}
        try:
            response = requests.post(url, data=payload, files=files)
            print("[Telegram] Đã gửi cảnh báo thành công!")
        except Exception as e:
            print(f"[Telegram Error] {e}")

# Tải mô hình YOLOv8 bản nhẹ (nano)
print("[Info] Đang tải mô hình YOLOv8...")
model = YOLO("yolov8n.pt")

# Khởi động Picamera2
print("[Info] Đang khởi động Picamera2...")
picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(main={"size": (640, 480), "format": "RGB888"}))
picam2.start()

print("[Info] Bắt đầu hệ thống giám sát xâm nhập. Nhấn Ctrl+C để thoát.")

try:
    while True:
        # Đọc khung hình từ Picamera2
        frame = picam2.capture_array()
        # Chuyển đổi định dạng RGB sang BGR cho OpenCV và YOLO
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # Chạy nhận diện AI với YOLOv8
        results = model(frame, verbose=False)
        
        # Duyệt qua các đối tượng nhận diện được
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id]
                conf = float(box.conf[0])

                # Phát hiện người ('person') với độ tin cậy > 50%
                if class_name == 'person' and conf > 0.5:
                    print(f"[Alert] Phát hiện {class_name} ({conf:.2f})!")
                    
                    # Lưu lại hình ảnh hiện tại
                    img_path = "intrusion.jpg"
                    cv2.imwrite(img_path, frame)
                    
                    # Gửi cảnh báo Telegram
                    send_telegram_alert(img_path, "⚠️ CẢNH BÁO: PPhát hiện có người lạ xâm nhập ")
                    
                    # Tạm dừng 10 giây để tránh spam
                    time.sleep(10)

except KeyboardInterrupt:
    print("\n[Info] Đã dừng hệ thống bởi người dùng.")

finally:
    picam2.stop()
    cv2.destroyAllWindows()
