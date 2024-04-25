import numpy as np
import matplotlib.pyplot as plt
import cv2

# Load the image
image_path = 'hafta10/goruntuler/brain.png'
image_cv = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
image_array = image_cv
# Apply Fourier transform using OpenCV
F1_cv = np.fft.fft2(image_cv)
F2_cv = np.fft.fftshift(F1_cv)

# Define the size of the low pass filter
(h, w) = image_array.shape
half_h, half_w = h // 2, w // 2

# Set filter size (diameter)
d = 30

# Create low pass filter mask
Y, X = np.ogrid[:h, :w]
distance = np.sqrt((X - half_w)**2 + (Y - half_h)**2)
mask = distance <= d

# Apply the same mask for the low-pass filter
F2_cv_filtered = F2_cv * mask

# Inverse Fourier Transform to get the cleaned image
F2_cv_inverse = np.fft.ifftshift(F2_cv_filtered)
image_cv_filtered = np.fft.ifft2(F2_cv_inverse)
image_cv_filtered = np.abs(image_cv_filtered)

# Convert the processed image to uint8 type for OpenCV to save it correctly
image_cv_filtered_uint8 = np.uint8(image_cv_filtered)

# Plot the original and the filtered image using OpenCV processing
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
ax1.imshow(image_cv, cmap='gray')
ax1.title.set_text('Original Image')
ax2.imshow(image_cv_filtered_uint8, cmap='gray')
ax2.title.set_text('Filtered Image (OpenCV)')
plt.show()