import numpy as np
import cv2

daire = np.zeros((512, 512, 3), np.uint8) + 255
cv2.circle(daire, (256, 256), 50, (255, 255, 0), -1)
cv2.imshow("Daire", daire)

kare = np.zeros((512, 512, 3), np.uint8) + 255
cv2.rectangle(kare, (150, 150), (350, 350), (0, 255, 0), -1)
cv2.imshow("Kare", kare)

combined_image = cv2.addWeighted(daire, 0.3, kare, 0.7, 0.0)
cv2.imshow("Combined", combined_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
