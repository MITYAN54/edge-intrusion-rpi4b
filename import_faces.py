import shutil
from datetime import datetime
from pathlib import Path
import cv2
import camera_telegram_bot as bot

SKIP = {"stranger_temp", "ten_cua_ban"}
db = bot.load_db()
n = 0

def add_img(who, p):
    global n
    f = cv2.imread(str(p))
    if f is None:
        return
    ok, rsn, box, w = bot.check_photo_for_enroll(f, True)
    if not ok or box is None:
        print("SKIP", p, rsn)
        return
    db.setdefault(who, []).append(bot.extract_embedding(f, box))
    d = bot.FACES_DIR / who
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, d / f"{p.stem}_{datetime.now():%H%M%S}{p.suffix}")
    print("OK", who, p, w)
    n += 1

root = Path("/home/piwa/dataset")
if root.exists():
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and sub.name not in SKIP:
            for p in sorted(sub.rglob("*")):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    add_img(sub.name, p)

p2 = Path("/home/piwa/known_faces/an.jpg")
if p2.exists():
    add_img("AN", p2)

bot.save_db(db)
print("DONE:", n, list(db.keys()))
