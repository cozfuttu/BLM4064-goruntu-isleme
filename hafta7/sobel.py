import numpy as np
import cv2
import matplotlib.pyplot as plt

def convolve2d(image, kernel):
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

sobel_y = np.array([[1,2,1], [0,0,0], [-1,-2,-1]])
sobel_x = np.array([[-1,0,1], [-2,0,2], [-1,0,1]])

img = cv2.imread("hafta7/goruntuler/image.jpg", cv2.IMREAD_GRAYSCALE)
dikey_kenarlar = convolve2d(img, sobel_y)
yatay_kenarlar = convolve2d(img, sobel_x)
kenarlar = dikey_kenarlar + yatay_kenarlar

plt.figure(figsize=(20,10))

# Orijinal görüntü
plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Orijinal Görüntü')
plt.axis('off')

# Keskinleştirilmiş görüntü
plt.subplot(1, 2, 2)
plt.imshow(kenarlar, cmap='gray')
plt.title('Keskinleştirilmiş Görüntü')
plt.axis('off')

plt.show()