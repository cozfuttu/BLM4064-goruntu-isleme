import numpy as np
import cv2

image = cv2.imread("hafta3/goruntuler/img.jpg")

# original image
cv2.imshow("Original Image", image)

# symettric image y-axis
image = cv2.flip(image, 1)
cv2.imshow("Y-Symettric Image", image)

# symettric image x-axis
image = cv2.flip(image, 0)
cv2.imshow("X-Symettric Image", image)

cv2.waitKey(0)
cv2.destroyAllWindows()