import cv2
import numpy as np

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

def gaussian_blur(image):
    gaussian_matrix_kernel = np.array([[0,1,0], [1,-3,1], [0,1,0]])
    return convolve2d(image, gaussian_matrix_kernel)

def sobel_sharpen(image):
    sobel_y = np.array([[1,2,1], [0,0,0], [-1,-2,-1]])
    sobel_x = np.array([[-1,0,1], [-2,0,2], [-1,0,1]])

    dikey_kenarlar = convolve2d(image, sobel_y)
    yatay_kenarlar = convolve2d(image, sobel_x)
    return dikey_kenarlar + yatay_kenarlar

# Görüntüyü gri tonlamaya çevirin
image = cv2.imread('./goruntuler/serhat_hoca.png')
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Gürültü azaltma için Gaussian Blurring uygulayın
blurred_image = gaussian_blur(gray_image)

cv2.imwrite('./goruntuler/serhat_hoca_gaussian.png', blurred_image)

# Kenarları belirlemek için Sobel kenar algılamayı kullanın
edges = sobel_sharpen(blurred_image)

cv2.imwrite('./goruntuler/serhat_hoca_edges.png', edges)

# Eşikleme (Thresholding)
# _, threshold_image = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
_, threshold_image = cv2.threshold(edges, 32, 255, cv2.THRESH_BINARY)

cv2.imwrite('./goruntuler/serhat_hoca_threshold.png', threshold_image)

# Bağlantılı bileşen analizi ile nesneleri ayırın
contours, contour_image = cv2.findContours(threshold_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

cv2.imwrite('./goruntuler/serhat_hoca_contour.png', threshold_image)

# Her bir tespit edilen konturu görüntüde gösterin
for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Sonucu gösterin
cv2.imshow('Detected Characters', image)
cv2.waitKey(0)
cv2.destroyAllWindows()