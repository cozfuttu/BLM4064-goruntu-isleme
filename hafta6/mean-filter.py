import cv2
import numpy as np
import random

image = cv2.imread('hafta6/goruntuler/amed_noisy.jpeg', 0)

height, width = image.shape

mean_image = np.zeros_like(image)
result = 0

for j in range(1, height - 1):
  for i in range(1, width - 1):
    for y in range(-1, 2):
      for x in range(-1, 2):
        result = result + image[j+y, i+x]
    mean_image[j][i] = int(result / 9)
    result = 0

cv2.imshow('Noisy Image', mean_image)
cv2.imwrite('hafta6/goruntuler/amed_mean.jpeg', mean_image)

cv2.waitKey(0)
cv2.destroyAllWindows()