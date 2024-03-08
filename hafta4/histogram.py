import cv2
import matplotlib.pyplot as plt

image_path = 'hafta4/Goruntuler/1.png'

# Load the image using OpenCV
image_cv = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Calculate histogram using OpenCV
histogram = cv2.calcHist([image_cv], [0], None, [256], [0, 256])

# Plot histogram
plt.figure(figsize=(10,5))
plt.plot(histogram, color='black')
plt.title('Histogram of Grayscale Pixel Intensities')
plt.xlabel('Pixel Intensity')
plt.ylabel('Frequency')
plt.grid(True)
plt.xlim([0, 256])
plt.show()
