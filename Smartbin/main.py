#!/usr/bin/env python3
# Tempat sampah pintar: webcam + best.onnx (YOLO) + servo (lgpio)
import time
from collections import deque

import cv2
import lgpio
from ultralytics import YOLO

# ================== PENGATURAN DETEKSI ==================
MODEL_PATH = "best.onnx"
IMG_SIZE = 640          # harus sama dengan ukuran export model
CONF_MIN = 0.60         # minimal keyakinan deteksi
STABIL_FRAME = 3        # harus terdeteksi N frame berturut-turut
KAMERA_ID = 0

# Kelas model: Anorganik, B3, Organik, Residu
# Residu tidak punya tong. Isi None (diabaikan) atau "anorganik"
RESIDU_KE = None

TONG = {
    "Anorganik": "anorganik",
    "B3": "b3",
    "Organik": "organik",
    "Residu": RESIDU_KE,
}

# ================== PENGATURAN SERVO (dari self test) ==================
SERVOS = {
    "organik": {
        "nama": "Organik", "pin": 12,
        "diam": 1500, "arah": 3,
        "v_buka": 142.5, "v_tutup": 11,
        "t_buka": 0.6, "t_tutup": 3, "tahan": 2.5,
    },
    "anorganik": {
        "nama": "Anorganik", "pin": 13,
        "diam": 1500, "arah": 3,
        "v_buka": 142.5, "v_tutup": 11,
        "t_buka": 0.6, "t_tutup": 3, "tahan": 2.5,
    },
    "b3": {
        "nama": "B3", "pin": 19,
        "diam": 1500, "arah": 3,
        "v_buka": 142.5, "v_tutup": 11,
        "t_buka": 0.6, "t_tutup": 3, "tahan": 2.5,
    },
}
# =======================================================================


def ramp(x):
    if x < 0.25:
        return x / 0.25
    if x > 0.75:
        return (1 - x) / 0.25
    return 1.0


def batas(us):
    return max(500, min(2500, int(us)))


def putar(h, pin, diam, v, dur):
    t0 = time.perf_counter()
    while True:
        t = (time.perf_counter() - t0) / dur
        if t >= 1.0:
            break
        lgpio.tx_servo(h, pin, batas(diam + v * ramp(t)), 50)
        time.sleep(0.02)
    lgpio.tx_servo(h, pin, diam, 50)


def satu(h, c):
    """Satu siklus: buka -> tahan -> tutup (sama persis dengan self test)."""
    pin = c["pin"]
    lgpio.gpio_claim_output(h, pin, 0, 0)
    print("[" + c["nama"] + "] GPIO" + str(pin))
    lgpio.tx_servo(h, pin, c["diam"], 50)
    time.sleep(0.5)
    print("  buka")
    putar(h, pin, c["diam"], c["arah"] * c["v_buka"], c["t_buka"])
    print("  tahan", c["tahan"], "detik")
    time.sleep(c["tahan"])
    print("  tutup pelan")
    putar(h, pin, c["diam"], -c["arah"] * c["v_tutup"], c["t_tutup"])
    time.sleep(0.5)
    lgpio.tx_servo(h, pin, 0)
    lgpio.gpio_free(h, pin)


def main():
    h = lgpio.gpiochip_open(0)

    print("Memuat model...")
    model = YOLO(MODEL_PATH, task="detect")

    cap = cv2.VideoCapture(KAMERA_ID)
    if not cap.isOpened():
        lgpio.gpiochip_close(h)
        raise SystemExit("Error: webcam tidak dapat dibuka.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    riwayat = deque(maxlen=STABIL_FRAME)
    print("Siap. Tekan Ctrl+C untuk berhenti.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            hasil = model.predict(frame, imgsz=IMG_SIZE, conf=CONF_MIN,
                                  verbose=False)[0]

            tong = None
            if len(hasil.boxes) > 0:
                i = int(hasil.boxes.conf.argmax())
                kelas = hasil.names[int(hasil.boxes.cls[i])]
                tong = TONG.get(kelas)
                print("Terdeteksi: %s (%.2f) -> %s"
                      % (kelas, float(hasil.boxes.conf[i]), tong))

            riwayat.append(tong)

            # buka hanya jika N frame terakhir konsisten
            if tong and len(riwayat) == STABIL_FRAME and len(set(riwayat)) == 1:
                satu(h, SERVOS[tong])
                riwayat.clear()
                time.sleep(1)
                for _ in range(10):     # buang frame lama di buffer kamera
                    cap.read()

            # Untuk debug dengan monitor, hapus tanda # di 2 baris ini:
            # cv2.imshow("SmartBin", hasil.plot())
            # if cv2.waitKey(1) & 0xFF == ord("q"): break

    except KeyboardInterrupt:
        print("Dihentikan.")
    finally:
        cap.release()
        for c in SERVOS.values():
            try:
                lgpio.tx_servo(h, c["pin"], 0)
            except Exception:
                pass
        lgpio.gpiochip_close(h)


if __name__ == "__main__":
    main()
