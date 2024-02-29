import cv2
import numpy as np

# Read the image
image = cv2.imread('hafta3/goruntuler/kontrast.png')

# Convert to grayscale (optional, depending on your image)
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply contrast stretching
min_val, max_val = 0, 255
contrast_stretched = cv2.normalize(gray_image, None, alpha=min_val, beta=max_val, norm_type=cv2.NORM_MINMAX)

# Save or display the result
cv2.imshow('contrast_stretched', contrast_stretched)

cv2.waitKey(0)
cv2.destroyAllWindows()
