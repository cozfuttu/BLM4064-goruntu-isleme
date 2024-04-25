from matplotlib import pyplot as plt
import numpy as np
import cv2

# Load the image
image_path = 'hafta10/goruntuler/2.jpg'
image = cv2.imread(image_path, 0)

# Compute the 2D Fourier Transform of the image
f = np.fft.fft2(image)
fshift = np.fft.fftshift(f)

# Define the shape of the high pass filter
rows, cols = image.shape
crow, ccol = rows//2 , cols//2

# Create a high pass filter mask
# Here we start with 1s and set to 0 the low frequencies
mask = np.ones((rows, cols), np.uint8)
r = 30 # radius of the circle where we set the frequencies to 0
center = [crow, ccol]
x, y = np.ogrid[:rows, :cols]
mask_area = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= r*r
mask[mask_area] = 0

# Apply the mask and inverse Fourier Transform to get the image back
fshift = fshift * mask
f_ishift = np.fft.ifftshift(fshift)
img_back = np.fft.ifft2(f_ishift)
img_back = np.real(img_back)

# Show the original and enhanced image
plt.figure(figsize=(10, 5))

plt.subplot(121),plt.imshow(image, cmap = 'gray')
plt.title('Input Image'), plt.xticks([]), plt.yticks([])

plt.subplot(122),plt.imshow(img_back, cmap = 'gray')
plt.title('Image after HPF'), plt.xticks([]), plt.yticks([])

plt.show()
