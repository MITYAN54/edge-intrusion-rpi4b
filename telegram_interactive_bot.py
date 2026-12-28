import os
import cv2
import face_recognition
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# Thay token và chat_id của bạn vào đây
TOKEN = "8929567931:AAGyNFjMSPxpAE0ZhfZam4pGDaJD5CRBwkA"
CHAT_ID_ALLOWED = "8818213898"  # (Tùy chọn) ID của bạn để bảo mật bot

KNOWN_FACES_DIR = "known_faces"
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# Biến lưu trạng thái chờ nhập tên cho khuôn mặt lạ
pending_faces = {}


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
  await update.message.reply_text(
      "🤖 Chào bạn! Hãy gửi một bức ảnh chụp khuôn mặt vào đây, tôi sẽ"
      " giúp bạn kiểm tra."
  )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
  user_id = update.message.from_user.id
  photo_file = await update.message.photo[-1].get_file()

  # Tải ảnh người dùng gửi lên
  photo_path = f"temp_{user_id}.jpg"
  await photo_file.download_to_drive(photo_path)

  # Trích xuất khuôn mặt bằng face_recognition
  image = face_recognition.load_image_file(photo_path)
  encodings = face_recognition.face_encodings(image)

  if not encodings:
    await update.message.reply_text(
        "❌ Không tìm thấy khuôn mặt nào trong ảnh. Vui lòng gửi ảnh rõ"
        " mặt hơn!"
    )
    if os.path.exists(photo_path):
      os.remove(photo_path)
    return

  current_face_encoding = encodings[0]

  # Tải danh sách người quen từ thư mục known_faces
  known_face_encodings = []
  known_face_names = []

  if os.path.exists(KNOWN_FACES_DIR):
    for filename in os.listdir(KNOWN_FACES_DIR):
      if filename.endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(KNOWN_FACES_DIR, filename)
        known_img = face_recognition.load_image_file(img_path)
        known_encs = face_recognition.face_encodings(known_img)
        if known_encs:
          known_face_encodings.append(known_encs[0])
          name = os.path.splitext(filename)[0].replace("_", " ").title()
          known_face_names.append(name)

  is_known = False
  matched_name = ""

  if known_face_encodings:
    matches = face_recognition.compare_faces(
        known_face_encodings, current_face_encoding, tolerance=0.5
    )
    if True in matches:
      first_match_index = matches.index(True)
      matched_name = known_face_names[first_match_index]
      is_known = True

  if is_known:
    # Trường hợp 1: Nhận diện ra người quen -> Báo tin nhắn chào mừng
    await update.message.reply_text(
        f"✅ Hệ thống ghi nhận: {matched_name} đã về nhà."
    )
    if os.path.exists(photo_path):
      os.remove(photo_path)
  else:
    # Trường hợp 2: Gặp người lạ -> Cảnh báo ngay lập tức và hỏi tên để lưu
    with open(photo_path, "rb") as photo:
      await update.message.reply_photo(
          photo=photo,
          caption=(
              "🚨 CẢNH BÁO: Phát hiện khuôn mặt lạ xâm nhập!\n\n🤔 Đây có"
              " phải người quen không? Nếu có, hãy nhắn tên của người này"
              " vào đây để lưu lại:"
          ),
      )

    # Lưu lại encoding và ảnh tạm để chờ nhận tin nhắn tên từ bạn
    pending_faces[user_id] = current_face_encoding
    cv2.imwrite("temp_face_process.jpg", cv2.imread(photo_path))

    if os.path.exists(photo_path):
      os.remove(photo_path)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
  user_id = update.message.from_user.id

  # Kiểm tra xem người dùng này có đang trong trạng thái chờ nhập tên cho mặt lạ không
  if user_id in pending_faces:
    name = update.message.text.strip()
    filename = name.lower().replace(" ", "_") + ".jpg"
    save_path = os.path.join(KNOWN_FACES_DIR, filename)

    # Di chuyển ảnh tạm vào thư mục known_faces chính thức
    if os.path.exists("temp_face_process.jpg"):
      os.rename("temp_face_process.jpg", save_path)

    del pending_faces[user_id]
    await update.message.reply_text(
        f"🎉 Đã lưu thành công! Từ bây giờ **{name}** được tính là người quen"
        " trong hệ thống."
    )
  else:
    await update.message.reply_text(
        "Bạn hãy gửi một bức ảnh trước để hệ thống kiểm tra nhé!"
    )


def main():
  app = ApplicationBuilder().token(TOKEN).build()

  app.add_handler(CommandHandler("start", start))
  app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
  app.add_handler(
      MessageHandler(filters.TEXT & (~filters.COMMAND), handle_text)
  )

  print("[Info] Bot Telegram đang chạy... Nhấn Ctrl+C để dừng.")
  app.run_polling()


if __name__ == "__main__":
  main()
