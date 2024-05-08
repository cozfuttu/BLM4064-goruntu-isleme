import cv2
import numpy as np

def convolve2d(image, kernel):
    result = np.zeros_like(image, dtype=float)

    padding_height = kernel.shape[0] // 2
    padding_width = kernel.shape[1] // 2
    padded_image = np.pad(image, (padding_width, padding_height), mode="reflect")

    height, width = image.shape
    for y in range(height):
        for x in range(width):
            result[y,x] = np.sum(kernel * padded_image[y:y+kernel.shape[0], x:x+kernel.shape[1]])
            
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

def gaussian_blur(image):
    gaussian_matrix_kernel = np.array([[0,1,0], [1,-3,1], [0,1,0]])
    return convolve2d(image, gaussian_matrix_kernel)

def sobel_sharpen(image):
    sobel_y = np.array([[1,2,1], [0,0,0], [-1,-2,-1]])
    sobel_x = np.array([[-1,0,1], [-2,0,2], [-1,0,1]])

    dikey_kenarlar = convolve2d(image, sobel_y)
    yatay_kenarlar = convolve2d(image, sobel_x)
    return dikey_kenarlar + yatay_kenarlar

def match_template(image, template):
    image = image.astype(np.float32)
    template = template.astype(np.float32)
    res = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    return np.max(res)

image = cv2.imread('./goruntuler/defne_correct.png')
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Gaussian Blur
blurred_image = gaussian_blur(gray_image)

cv2.imshow('After Gaussian Blur', blurred_image)

# Sobel Sharpen
edges = sobel_sharpen(blurred_image)

cv2.imshow('After Sobel Sharpen', edges)

# Thresholding
_, threshold_image = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY)

cv2.imshow('After Binary Thresholding', threshold_image) 

# Contour Detection
contours, _ = cv2.findContours(threshold_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

cv2.imshow('After Contour Detection', threshold_image)

# Text Detection
char_range = [str(i) for i in range(10)] + [chr(j) for j in range(65, 91)] + [chr(k) for k in range(97, 123)]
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