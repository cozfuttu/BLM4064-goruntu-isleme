import numpy as np
import cv2
import matplotlib.pyplot as plt

def sharpen(image, kernel):
    result = np.zeros_like(image, dtype=float)

    padding_height = kernel.shape[0] // 2
    padding_width = kernel.shape[1] // 2
    padded_image = np.pad(image, (padding_width, padding_height), mode="reflect")

    height, width = image.shape
    for y in range(height):
        for x in range(width):
            result[y,x] = np.sum(kernel * padded_image[y:y+kernel.shape[0], x:x+kernel.shape[1]])
            
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

laplacian_matrix = np.array([[0,1,0], [1,-4,1], [0,1,0]])

img = cv2.imread("hafta7/goruntuler/filtresim4.PNG", cv2.IMREAD_GRAYSCALE)
sharpened_image = sharpen(img, laplacian_matrix)
sharpened_image = cv2.subtract(img, sharpened_image)

# Histogramları görselleştir
plt.figure(figsize=(20,10))

# Orijinal görüntü
plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Orijinal Görüntü')
plt.axis('off')

# Keskinleştirilmiş görüntü
plt.subplot(1, 2, 2)
plt.imshow(sharpened_image, cmap='gray')
plt.title('Keskinleştirilmiş Görüntü')
plt.axis('off')

plt.show()