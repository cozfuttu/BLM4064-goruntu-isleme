import cv2
import numpy as np

image = cv2.imread('hafta5/goruntuler/img_symmetric.jpg')

height, width, channel = image.shape

flipped_image = np.zeros_like(image)

for y in range(height):
  for x in range(width):
    flipped_image[height - 1 - y, x] = image[y, x]

cv2.imshow('Symmetric Image', flipped_image)

cv2.waitKey(0)
cv2.destroyAllWindows()