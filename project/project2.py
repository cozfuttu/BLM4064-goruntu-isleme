import cv2
import numpy as np

def match_template(image, template):
    image = image.astype(np.float32)
    template = template.astype(np.float32)
    res = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    return np.max(res)

image = cv2.imread('./goruntuler/CAN_rosarivo.png')
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
_, thresh_image = cv2.threshold(blurred_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Contour Detection
contours, _ = cv2.findContours(thresh_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Text Detection
char_range = [str(i) for i in range(10)] + [chr(j) for j in range(65, 91)] + [chr(k) for k in range(97, 122)]
templates = {}
for char in char_range:
    if 'A' <= char <= 'Z':
        templates[char] = cv2.imread(f'./goruntuler/templates/roboto/uppercase/{char}.jpg', 0)
    elif 'a' <= char <= 'z':
        templates[char] = cv2.imread(f'./goruntuler/templates/roboto/lowercase/{char}.jpg', 0)
    elif 0 <= int(char) <= 9:
        templates[char] = cv2.imread(f'./goruntuler/templates/roboto/numbers/{char}.jpg', 0)

for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cropped_letter = gray_image[y:y+h, x:x+w]
    
    scores = {char: match_template(cropped_letter, template) for char, template in templates.items()}
    predicted_char = max(scores, key=scores.get)
    
    cv2.putText(image, predicted_char, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)

cv2.imshow('Detected Characters', image)
cv2.waitKey(0)
cv2.destroyAllWindows()