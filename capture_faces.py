import cv2
import os

person_name = "ten_cua_ban"
save_dir = f"dataset/{person_name}"
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
count = 0

print("Nhấn 'c' để chụp ảnh, nhấn 'q' để thoát.")
print("Hãy thay đổi góc độ: Chính diện -> Nghiêng trái -> Nghiêng phải -> Ngước/Cúi nhẹ.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    cv2.imshow("Thu thap khuon mat da goc", frame)
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('c'):
        count += 1
        img_path = os.path.join(save_dir, f"face_{count}.jpg")
        cv2.imwrite(img_path, frame)
        print(f"Đã lưu ảnh thứ {count} (Đảm bảo đa dạng góc độ!)")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Đã lưu tổng cộng {count} ảnh vào thư mục {save_dir}.")
