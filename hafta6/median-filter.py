import cv2
import numpy as np
import random

image = cv2.imread('hafta6/goruntuler/amed_noisy.jpeg', 0)

height, width = image.shape

median_image = np.zeros_like(image)
median_array = np.zeros(9)
result = 0

for j in range(1, height-1):
  for i in range(1, width-1):
    median_array[0] = image[j-1, i-1]
    median_array[1] = image[j, i-1]
    median_array[2] = image[j+1, i-1]
    median_array[3] = image[j-1, i]
    median_array[4] = image[j, i]
    median_array[5] = image[j+1, i]
    median_array[6] = image[j-1, i+1]
    median_array[7] = image[j, i+1]
    median_array[8] = image[j+1, i+1]

    # sort the array
    median_array.sort()
    # put the median number into output array
    median_image[j][i] = median_array[4]

cv2.imshow('Median Image', median_image)
cv2.imwrite('hafta6/goruntuler/amed_median.jpeg', median_image)

cv2.waitKey(0)
cv2.destroyAllWindows()