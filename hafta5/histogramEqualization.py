import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = 'hafta5/goruntuler/kontrast.jpg'
image_cv2 = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE) # Histogram eşitleme genellikle gri tonlamalı görüntüler üzerinde yapılır

height, width = image_cv2.shape

# Histogramı hesapla
histogram = [0] * 256
for y in range(height):
  for x in range(width):
    histogram[image_cv2[y, x]] += 1

# Kümülatif dağılım fonksiyonu (CDF) hesapla
cdf = [0] * 256
cumulative_sum = 0
for i in range(256):
    cumulative_sum += histogram[i]
    cdf[i] = cumulative_sum

# Histogram eşitleme
equalized_image = np.zeros_like(image_cv2)
cdf_min = cdf[0]
for y in range(height):
  for x in range(width):
    equalized_image[y, x] = 255 * (cdf[image_cv2[y, x]] - cdf_min) / (height * width - cdf_min)

# Histogramı hesapla
histogram_equalized = [0] * 256
for y in range(height):
  for x in range(width):
    histogram_equalized[equalized_image[y, x]] += 1

# Histogramları görselleştir
plt.figure(figsize=(20,10))

# Orijinal görüntü
plt.subplot(1, 2, 1)
plt.imshow(image_cv2, cmap='gray')
plt.title('Orijinal Görüntü')
plt.axis('off')

# Histogramı eşitlenmiş görüntü
plt.subplot(1, 2, 2)
plt.imshow(equalized_image, cmap='gray')
plt.title('Histogramı Eşitlenmiş Görüntü')
plt.axis('off')

plt.show()