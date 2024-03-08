import cv2
import numpy as np

# Load the input and template images
input_image_path = 'hafta4/Goruntuler/Lenna.png'
template_image_path = 'hafta4/Goruntuler/Sunset.jpg'

input_image = cv2.imread(input_image_path)
template_image = cv2.imread(template_image_path)

# Convert images to grayscale
input_gray = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)
template_gray = cv2.cvtColor(template_image, cv2.COLOR_BGR2GRAY)

# Calculate the histograms and the cumulative distribution functions (CDF)
input_hist, _ = np.histogram(input_gray.flatten(), 256, [0,256])
input_cdf = input_hist.cumsum()

template_hist, _ = np.histogram(template_gray.flatten(), 256, [0,256])
template_cdf = template_hist.cumsum()

# Normalize the CDF
input_cdf_normalized = input_cdf * float(template_hist.max()) / input_cdf.max()
template_cdf_normalized = template_cdf * float(template_hist.max()) / template_cdf.max()

# Create a lookup table to map the pixel values from the input image to the template image
lookup_table = np.zeros(256)
for i in range(256):
    # Find the closest value in the template CDF to the input CDF
    closest_value = np.abs(template_cdf_normalized - input_cdf_normalized[i]).argmin()
    lookup_table[i] = closest_value

# Apply the mapping to get the final result
input_matched = cv2.LUT(input_gray, lookup_table).astype(np.uint8)

# Display the result
cv2.imshow('Input Image', input_gray)
cv2.imshow('Template Image', template_gray)
cv2.imshow('Matched Image', input_matched)
cv2.waitKey(0)
cv2.destroyAllWindows()