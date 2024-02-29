import cv2
import numpy as np

logo = cv2.imread("hafta3/goruntuler/youtube.png")
okul = cv2.imread("hafta3/goruntuler/amed.jpeg")

x, y, z = logo.shape
roi = okul[0:x, 0:y]

logo_gray = cv2.cvtColor(logo, cv2.COLOR_BGR2GRAY)

ret, mask = cv2.threshold(logo_gray, 155, 255, cv2.THRESH_BINARY)

mask_inv = cv2.bitwise_not(mask)

logo_bg = cv2.bitwise_and(roi, roi, mask=mask)
okul_fg = cv2.bitwise_and(logo, logo, mask=mask_inv)

combined = cv2.add(logo_bg, okul_fg)
okul[0:x, 0:y] = combined

cv2.imshow("Combined", okul)

cv2.waitKey(0)
cv2.destroyAllWindows()