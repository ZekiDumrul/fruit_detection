import cv2
import numpy as np

# Görseli yükle
image_path = r"C:\Users\Zeki\Desktop\resim\fruits.jpg"
image = cv2.imread(image_path)

#Görseli boyutlandýr
resized = cv2.resize(image, (600, 600))  # Daha rahat görünüm için

#Gray ve blur islemleri
gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Trackbar fonk
def nothing(x):
    pass

# Pencere oluþtur
cv2.namedWindow("Canny Kenar algilama")

# Trackbar ekle
cv2.createTrackbar("Threshold1", "Canny Kenar algilama", 50, 255, nothing)
cv2.createTrackbar("Threshold2", "Canny Kenar algilama", 150, 255, nothing)

while True:
    # Trackbar deðerlerini oku
    t1 = cv2.getTrackbarPos("Threshold1", "Canny Kenar algilama")
    t2 = cv2.getTrackbarPos("Threshold2", "Canny Kenar algilama")

    # Kenar tespiti
    edges = cv2.Canny(blur, t1, t2)

    # Kenarlarý kalýnlaþtýr 
    dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    # Kontur bul
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bgr_image = resized.copy()

    count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 300:  # kucuk nesneleri yok say
            count += 1
            # Konturu çiz
            cv2.drawContours(bgr_image, [cnt], -1, (0, 255, 0), 2)

            # Merkez bul 
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"]) # x ekseni
                cy = int(M["m01"] / M["m00"]) # y ekseni
                # Nesneyi numaralandýr
                cv2.putText(bgr_image, str(count), (cx - 10, cy - 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Görselleri göster
    cv2.imshow("Edges", edges)
    cv2.imshow("Detected Objects", bgr_image)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC ile çýk
        break

cv2.destroyAllWindows()
