import matplotlib.pyplot as plt
import cv2

# Load the image from file
image_path = 'hafta4/Goruntuler/5.jpg'

# Load the image using OpenCV
image_cv = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# create a CLAHE object (Arguments are optional).
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
cl1 = clahe.apply(image_cv)

equalized_image = cv2.equalizeHist(image_cv)

plt.figure(figsize=(20,10))

# Original image
plt.subplot(1, 2, 1)
plt.imshow(image_cv, cmap='gray')
plt.title('Orijinal Görüntü')
plt.axis('off')

# Improved image
plt.subplot(1, 2, 2)
plt.imshow(equalized_image, cmap='gray')
plt.title('Histogramı Eşitlenmiş Görüntü')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(cl1, cmap='gray')
plt.title('Local Histogramı Eşitlenmiş Görüntü')
plt.axis('off')

plt.show()