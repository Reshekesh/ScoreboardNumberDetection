import cv2
import numpy as np

# Load image
image = cv2.imread("scoreboard.jpg")
if image is None:
    print("Error: Image not found. Check the filename!")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian Blur
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Threshold the image to get binary image
_, thresh = cv2.threshold(blur, 150, 255, cv2.THRESH_BINARY_INV)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Loop through contours and filter based on size
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    if h > 15 and w > 5:  # Filter small noise
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(image, "Number", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

# Save the annotated image
cv2.imwrite("annotated_scoreboard.jpg", image)

# Show the image (optional)
cv2.imshow("Detected Numbers", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
