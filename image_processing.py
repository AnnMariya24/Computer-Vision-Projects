import cv2
import numpy as np
import matplotlib.pyplot as plt

#Load an image
image = cv2.imread("./images/rottweiler.jpeg")
# Convert to RGB for correct Matplotlib display
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# Show image
plt.imshow(image_rgb)
plt.axis("off")
plt.show()
# Save the processed image
cv2.imwrite("output.jpg", image)


#Edge Detection using Canny
edges = cv2.Canny(image, 100, 200)
plt.imshow(edges, cmap='gray')
plt.title('Edge Detection')
plt.show()


#Thresholding-Converting image to Binary

img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
rgb_gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
plt.imshow(rgb_gray)
plt.title('RGB to Gray')
plt.show()
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.imshow(gray, cmap='gray')
plt.title('gray Image')
plt.show()
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
plt.imshow(binary, cmap='gray')
plt.title('Binary Image')
plt.show()
cv2.imwrite("Binary_output.jpg", binary) #TO save the processed image

#Morphological Operations

kernel = np.ones((5,5), np.uint8)
erosion = cv2.erode(binary, kernel, iterations=1)
dilation = cv2.dilate(binary, kernel, iterations=1)
plt.subplot(1,2,1)
plt.imshow(erosion, cmap='gray')
plt.title('Erosion')
plt.subplot(1,2,2)
plt.imshow(dilation, cmap='gray')
plt.title('Dilation')
plt.show()