import cv2
import numpy as np
import random

image = cv2.imread('hafta6/goruntuler/amed.jpeg')

height, width, channel = image.shape

noisy_image = np.zeros_like(image)

for y in range(height):
  for x in range(width):
    noisy_image[y, x] = image[y, x]
    if (random.randint(1,1000) > 998):
      noisy_image[y, x] = 255
    if (random.randint(1,1000) < 2):
      noisy_image[y, x] = 0

cv2.imshow('Noisy Image', noisy_image)
cv2.imwrite('hafta6/goruntuler/amed_noisy.jpeg', noisy_image)

cv2.waitKey(0)
cv2.destroyAllWindows()