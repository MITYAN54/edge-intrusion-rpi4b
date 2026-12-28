import cv2, os, subprocess, sys, time
sys.path.append("/home/piwa/sensor_seq")
from intrusion_controller import IntrusionController

r = subprocess.run(["rpicam-still","-o","/home/piwa/tmp_captures/t.jpg","--immediate","-t","1"], capture_output=True)
print("CAM:", r.returncode, os.path.exists("/home/piwa/tmp_captures/t.jpg"))
fr = cv2.imread("/home/piwa/tmp_captures/t.jpg")
print("SHAPE:", None if fr is None else fr.shape)

ctrl = IntrusionController(lambda a: print("ALERT:", a.level, a.kind), lambda: (False,False,False,fr,False,False), None)
for _ in range(25):
    info = ctrl.vib.step_sample()
    if info: print("VIB:", info.get("heavy_hit"), info.get("p_sum"), info.get("s_sum"))
    ctrl.tick(); time.sleep(0.2)
ctrl.close()
