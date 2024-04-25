import numpy as np
import matplotlib.pyplot as plt
import cv2

# Load the image
img_path = 'hafta10/goruntuler/hibiscus.jpg'
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
img_array = np.array(img)

# Perform the Fourier transform
f_transform = np.fft.fft2(img_array)
f_shift = np.fft.fftshift(f_transform)

# Define the function to apply mask for center frequencies
def apply_mask(f_shift, keep_fraction):
    rows, cols = f_shift.shape
    crow, ccol = rows // 2, cols // 2

    # Create a mask first, center square is 1, remaining all zeros
    mask = np.zeros((rows, cols), np.uint8)
    mask[crow - int(rows * keep_fraction / 2):crow + int(rows * keep_fraction / 2),
         ccol - int(cols * keep_fraction / 2):ccol + int(cols * keep_fraction / 2)] = 1

    # Apply mask and inverse DFT
    f_shift_masked = f_shift * mask
    f_ishift = np.fft.ifftshift(f_shift_masked)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)

    return img_back

# Apply the mask for 10% and 50% center frequencies
img_back_10 = apply_mask(f_shift, 0.10)
img_back_50 = apply_mask(f_shift, 0.50)

# Plotting the original and compressed images side by side
fig, ax = plt.subplots(1, 3, figsize=(12, 5))

# Original Image
ax[0].imshow(img_array, cmap='gray')
ax[0].set_title('Original Image')
ax[0].axis('off')

# Image with 10% frequency preserved
ax[1].imshow(img_back_10, cmap='gray')
ax[1].set_title('10% Frequencies')
ax[1].axis('off')

# Image with 50% frequency preserved
ax[2].imshow(img_back_50, cmap='gray')
ax[2].set_title('50% Frequencies')
ax[2].axis('off')

# Display the results
plt.tight_layout()
plt.show()