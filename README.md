# EXP-12 -PROJECT: Face Detection with Haar Cascades
## Name : Dhanappriya S
## Reg NO :212224230056
## Aim

To implement core computer vision tasks using OpenCV and Python in Jupyter Notebook:

1. **ROI segmentation** using a mask and `cv2.bitwise_and()`.
2. **Handwriting / text region detection** using grayscale conversion, Gaussian blur, Canny edge detection, and contour bounding boxes.
3. **Object detection with class labels** using a pretrained [MobileNet-SSD](https://github.com/chuanqi305/MobileNet-SSD) Caffe model via `cv2.dnn`.

---

## Overall Procedure

1. **Import libraries:**
Import `cv2`, `numpy`, and `matplotlib.pyplot` in your notebook cells.


2. **Segment ROI with bitwise AND:**
Load the image (`cv2.imread`), convert BGR to RGB for display, slice the target region of interest (ROI), copy it onto a zero-filled mask (`np.zeros_like`), apply `cv2.bitwise_and(image, mask)`, and plot the segmented output.


3. **Detect handwriting contours:**
Load the handwriting image, convert it to grayscale (`cv2.cvtColor`), smooth noise with `cv2.GaussianBlur`, detect edges using `cv2.Canny`, extract external contours (`cv2.findContours`), filter by `cv2.contourArea`, and draw bounding rectangles (`cv2.rectangle`) around detected regions.


4. **Load MobileNet-SSD model:**
Place `deploy.prototxt` and `mobilenet_iter_73000.caffemodel` in your working directory, load the network with `cv2.dnn.readNetFromCaffe`, and define the class label dictionary.


5. **Run object detection:**
Read the input image, create a `300x300` blob with `cv2.dnn.blobFromImage`, pass it through `net.setInput` and `net.forward()`, filter detections above confidence `0.5`, scale bounding boxes to `(w, h)`, and draw boxes and class labels using `cv2.rectangle` and `cv2.putText`.


6. **Display results:**
Convert BGR images to RGB where needed and render final outputs with `plt.imshow()` and `plt.show()`.
## Code:
```python
# I) ROI Segmentation in an Image using Bitwise AND

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert the image into RGB
image = cv2.imread('photo.jpg') # Replace with your image path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Step 4: Set the pixels to display the ROI (Face)
roi = image[60:270, 90:290]

# Create a blank mask
mask = np.zeros_like(image)

# Place the face ROI on the mask
mask[60:270, 90:290] = roi

# Step 5: Perform bitwise conjunction of the two arrays using bitwise_and
segmented_roi = cv2.bitwise_and(image, mask)

# Step 6: Display the segmented ROI from the image
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()


# II) Handwriting Detection in an Image

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert it to RGB for displaying
image = cv2.imread('handwritte text.jpg') # Replace with your actual image file path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Convert BGR to RGB

# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # Convert to grayscale

# Step 3: Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0) # Apply Gaussian blur (5x5 kernel)

# Step 5: Use Canny edge detector to find edges
edges = cv2.Canny(blurred_image, 50, 150) # Detect edges using Canny (thresholds 50 and 150)

# Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

# Step 6: Find contours in the edged image
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Step 7: Filter contours based on area and draw bounding boxes
result_image = image.copy() # Create a copy of the original image to draw bounding boxes
for contour in contours:
    if cv2.contourArea(contour) > 50: # Filter out small areas
        x, y, w, h = cv2.boundingRect(contour) # Get the bounding box for the contour
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2) # Draw the rectangle

# Handwriting Detection Result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')


# III) Object Detection with Labels in an Image using MobileNet-SSD

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Set and add the config_file, weights to your folder
# Ensure you have the MobileNet-SSD files downloaded:
# Download: https://github.com/chuanqi305/MobileNet-SSD
config_file = 'deploy.prototxt' # Path to the config file
weights = 'mobilenet_iter_73000.caffemodel' # Path to the weights file

# Step 2: Use a pretrained DNN model (MobileNet-SSD v3)
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Step 4: Create a class label and print the same
class_labels = {0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat', 5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow', 11: 'diningtable', 12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person', 16: 'pottedplant', 17: 'sheep', 18: 'sofa', 19: 'train', 20: 'tvmonitor'}

# Step 5: Read the image
image = cv2.imread('picture.jpg') # Replace with your image path
(h, w) = image.shape[:2]

# Convert image to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)

# Step 6: Set the model and threshold to 0.5
net.setInput(blob)
detections = net.forward()

# Step 7: Flatten the index, confidence
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]
    if confidence > 0.5: # Confidence threshold
        index = int(detections[0, 0, i, 1]) # Get class index
        label = class_labels[index] # Get label name
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        # Step 8: Draw rectangles and labels on the image
        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image_rgb, label, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

# Step 9: Display the image using Matplotlib
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```
## Output:
<img width="605" height="461" alt="image" src="https://github.com/user-attachments/assets/9d358830-bf7f-4c8a-a21e-1508f8d26c57" />
<img width="700" height="435" alt="image" src="https://github.com/user-attachments/assets/e0f48134-e9af-4387-bd45-49e5c52dc2b9" />
<img width="655" height="412" alt="image" src="https://github.com/user-attachments/assets/6f84b22d-93f9-4b09-a75a-eae916fdbdb4" />
<img width="587" height="408" alt="image" src="https://github.com/user-attachments/assets/20752b85-e41f-4cd4-9dee-5bf8a6014cf8" />
<img width="777" height="412" alt="image" src="https://github.com/user-attachments/assets/bf98ae12-5550-4fa5-89da-8450e85d6328" />
<img width="791" height="338" alt="image" src="https://github.com/user-attachments/assets/b10b9f41-8828-443a-9e18-2c8035be1f94" />



## Result:
Thus to implement core computer vision tasks using OpenCV and Python in Jupyter Notebook was verified successfully.





