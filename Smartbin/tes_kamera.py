import cv2
from ultralytics import YOLO

# Load model ONNX hasil training terbaru Anda
# Pastikan file best.onnx berada di dalam folder yang sama (D:\yolo_sampah)
model = YOLO("best.onnx", task="detect")

# Membuka kamera laptop/webcam (Gunakan 0 untuk webcam default, atau 1 jika pakai kamera eksternal)
cap = cv2.VideoCapture(0)

# Cek apakah kamera berhasil dibuka
if not cap.isOpened():
    print("Error: Kamera tidak dapat dibuka.")
    exit()

print("Kamera aktif. Tekan tombol 'q' pada keyboard untuk keluar.")

while True:
    # Membaca frame per frame dari kamera
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari kamera.")
        break

    # Lakukan inference (deteksi objek) dengan YOLOv8 ONNX
    # conf=0.5 artinya objek ditampilkan jika tingkat keyakinan model di atas 50%
    results = model(frame, conf=0.5)

    # Memvisualisasikan hasil deteksi ke atas frame video
    annotated_frame = results[0].plot()

    # Menampilkan hasil video ke jendela layar
    cv2.imshow("Deteksi Sampah (Organik, Anorganik, B3) - CTRL-V", annotated_frame)

    # Tombol 'q' untuk keluar dari program
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Melepaskan resource kamera dan menutup jendela
cap.release()
cv2.destroyAllWindows()