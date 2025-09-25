#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Image Loading : Sampling and Quantization.
import cv2
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg" # Change to your image path
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB

# Display original image
plt.figure(figsize=(8, 6))
plt.imshow(image)
plt.title("Original Image")
plt.axis('off')
plt.show()

# Sampling (resizing) the image
scale_percent = 20  # Adjust the scale percentage as needed
width = int(image.shape[1] * scale_percent / 100)
height = int(image.shape[0] * scale_percent / 100)
dim = (width, height)
sampled_image = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)

# Display sampled image
plt.figure(figsize=(8, 6))
plt.imshow(sampled_image)
plt.title("Sampled Image")
plt.axis('off')
plt.show()

# Flatten the image to 2D array
flattened_image = sampled_image.reshape((-1, 3))

# Perform quantization using KMeans clustering
num_colors = 8  # Number of colors to quantize
kmeans = KMeans(n_clusters=num_colors)
kmeans.fit(flattened_image)

# Assign each pixel to the closest centroid
quantized_colors = kmeans.cluster_centers_[kmeans.labels_]

# Reshape quantized image
quantized_image = quantized_colors.reshape(sampled_image.shape)

# Display quantized image
plt.figure(figsize=(8, 6))
plt.imshow(quantized_image.astype(np.uint8))
plt.title("Quantized Image")
plt.axis('off')
plt.show()


# In[2]:


import cv2
import matplotlib.pyplot as plt

# Read an image
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg")

# Convert image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply binary thresholding (convert to binary image)
_, binary_image = cv2.threshold(gray_image, 128, 255, cv2.THRESH_BINARY)

# Plot the images using Matplotlib
plt.figure(figsize=(10, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(gray_image, cmap='gray')
plt.title('Grayscale Image')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(binary_image, cmap='gray')
plt.title('Binary Image')
plt.axis('off')

plt.show()


# In[3]:


import numpy as np
import cv2

# Load the image
image_path =   r"C:\Users\poorn\OneDrive\Desktop\dog1.jpg"# Change to your image path
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Read the image in grayscale

# Define a function to get the 4-connected neighbors of a pixel
def get_4_neighbors(image, x, y):
    neighbors = []
    rows, cols = image.shape

    if x > 0:
        neighbors.append(image[x - 1, y])  # Top neighbor
    if x < rows - 1:
        neighbors.append(image[x + 1, y])  # Bottom neighbor
    if y > 0:
        neighbors.append(image[x, y - 1])  # Left neighbor
    if y < cols - 1:
        neighbors.append(image[x, y + 1])  # Right neighbor

    return neighbors

x, y = 100, 100
neighbors = get_4_neighbors(image, x, y)
print("4 Neighbors of pixel at (100, 100):", neighbors)


# In[4]:


import numpy as np
import cv2

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Desktop\dog1.jpg"  # Change to your image path
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Read the image in grayscale

# Define a function to get the diagonal neighbors of a pixel
def get_diagonal_neighbors(image, x, y):
    neighbors = []
    rows, cols = image.shape

    if x > 0 and y > 0:
        neighbors.append(image[x - 1, y - 1])  # Top-left neighbor
    if x > 0 and y < cols - 1:
        neighbors.append(image[x - 1, y + 1])  # Top-right neighbor
    if x < rows - 1 and y > 0:
        neighbors.append(image[x + 1, y - 1])  # Bottom-left neighbor
    if x < rows - 1 and y < cols - 1:
        neighbors.append(image[x + 1, y + 1])  # Bottom-right neighbor

    return neighbors

# Example: Get diagonal neighbors of pixel at (100, 100)
x, y = 100, 100
neighbors = get_diagonal_neighbors(image, x, y)
print("Diagonal Neighbors of pixel at (100, 100):", neighbors)


# In[5]:


import numpy as np
import cv2

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Desktop\dog1.jpg" # Change to your image path
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Read the image in grayscale

# Define a function to get the 8-connected neighbors of a pixel
def get_8_neighbors(image, x, y):
    neighbors = []
    rows, cols = image.shape

    # Iterate over 3x3 neighborhood centered at (x, y)
    for i in range(max(0, x - 1), min(rows, x + 2)):
        for j in range(max(0, y - 1), min(cols, y + 2)):
            if (i, j) != (x, y):  # Exclude the center pixel
                neighbors.append(image[i, j])

    return neighbors

# Example: Get 8 neighbors of pixel at (100, 100)
x, y = 100, 100
neighbors = get_8_neighbors(image, x, y)
print("8 Neighbors of pixel at (100, 100):", neighbors)


# In[6]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"  # Change to your image path
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg")
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Apply thresholding to segment regions
_, binary_image = cv2.threshold(gray_image, 127, 255, cv2.THRESH_BINARY)  # Adjust threshold as needed

# Display the original and segmented images using matplotlib
plt.figure(figsize=(10, 6))

# Original Image
plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

# Segmented Image
plt.subplot(1, 2, 2)
plt.imshow(binary_image, cmap='gray')
plt.title('Segmented Image')
plt.axis('off')

plt.show()


# In[7]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image_path =  r"C:\Users\poorn\OneDrive\Pictures\pic.jpg" # Change to your image path
image = cv2.imread(image_path)
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Threshold the image
ret, thresh = cv2.threshold(gray_image, 127, 255, 0)

# Find contours
contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw contours on the original image
contour_image = np.copy(image)
cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)

# Plot the images
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB))
plt.title('Contours')
plt.axis('off')

plt.show()


# In[8]:


get_ipython().system('pip install opencv-python')


# In[9]:


import cv2
import matplotlib.pyplot as plt

# Load the images
image1_path =r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"  # Change to your first image path
image2_path = r"C:\Users\poorn\OneDrive\Pictures\pic1.jpg"  # Change to your second image path
 
image1 = cv2.imread(image1_path)
image2 = cv2.imread(image2_path)

# Resize images to the same dimensions if needed
image2 = cv2.resize(image2, (image1.shape[1], image1.shape[0]))

# Perform arithmetic operations
addition = cv2.add(image1, image2)
subtraction = cv2.subtract(image1, image2)
multiplication = cv2.multiply(image1, image2)
division = cv2.divide(image1, image2)

# Display the original images and the result of arithmetic operations
plt.figure(figsize=(12, 8))

# Original Image 1
plt.subplot(2, 3, 1)
plt.imshow(cv2.cvtColor(image1, cv2.COLOR_BGR2RGB))
plt.title('Image 1')
plt.axis('off')

# Original Image 2
plt.subplot(2, 3, 2)
plt.imshow(cv2.cvtColor(image2, cv2.COLOR_BGR2RGB))
plt.title('Image 2')
plt.axis('off')

# Addition
plt.subplot(2, 3, 3)
plt.imshow(cv2.cvtColor(addition, cv2.COLOR_BGR2RGB))
plt.title('Addition')
plt.axis('off')

# Subtraction
plt.subplot(2, 3, 4)
plt.imshow(cv2.cvtColor(subtraction, cv2.COLOR_BGR2RGB))
plt.title('Subtraction')
plt.axis('off')

# Multiplication
plt.subplot(2, 3, 5)
plt.imshow(cv2.cvtColor(multiplication, cv2.COLOR_BGR2RGB))
plt.title('Multiplication')
plt.axis('off')

# Division
plt.subplot(2, 3, 6)
plt.imshow(cv2.cvtColor(division, cv2.COLOR_BGR2RGB))
plt.title('Division')
plt.axis('off')

plt.show()


# In[10]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg" # Change to your image path
image = cv2.imread(image_path)

# Display the original image
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')
plt.show()

# Scaling factors (adjust as needed)
scale_x = 2  # Scale factor along the x-axis
scale_y = 5  # Scale factor along the y-axis

# Get the new dimensions
new_width = int(image.shape[1] * scale_x)
new_height = int(image.shape[0] * scale_y)
new_dimensions = (new_width, new_height)

# Perform scaling
scaled_image = cv2.resize(image, new_dimensions, interpolation=cv2.INTER_LINEAR)

# Display the scaled image
plt.imshow(cv2.cvtColor(scaled_image, cv2.COLOR_BGR2RGB))
plt.title('Scaled Image')
plt.axis('off')
plt.show()


# In[11]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg" # Change to your image path
image = cv2.imread(image_path)

# Specify rotation angle
angle = 45  # Specify the rotation angle in degrees

# Get image dimensions
height, width = image.shape[:2]

# Define rotation matrix
rotation_matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)

# Perform rotation
rotated_image = cv2.warpAffine(image, rotation_matrix, (width, height))

# Display original and rotated images
plt.figure(figsize=(10, 6))

# Original Image
plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

# Rotated Image
plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(rotated_image, cv2.COLOR_BGR2RGB))
plt.title('Rotated Image (Angle: 45 degrees)')
plt.axis('off')

plt.show()


# In[12]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"  # Change to your image path
image = cv2.imread(image_path)

# Define the translation matrix
dx = 10  # Translation along x-axis
dy = 80  # Translation along y-axis
translation_matrix = np.float32([[1, 0, dx],
                                 [0, 1, dy]])

# Apply the translation operation
translated_image = cv2.warpAffine(image, translation_matrix, (image.shape[1], image.shape[0]))

# Display the original and translated images using matplotlib
plt.figure(figsize=(10, 6))

# Original Image
plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

# Translated Image
plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(translated_image, cv2.COLOR_BGR2RGB))
plt.title('Translated Image (dx=60, dy=180)')
plt.axis('off')

plt.show()


# In[13]:


import cv2
import matplotlib.pyplot as plt

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"  # Change to your image path
image = cv2.imread(image_path)

# Perform reflection operation - for example, horizontal reflection
reflected_image_horizontal = cv2.flip(image, 1)

# Perform reflection operation - for example, vertical reflection
reflected_image_vertical = cv2.flip(image, 0)

# Perform reflection operation - for example, both horizontal and vertical reflection
reflected_image_both = cv2.flip(image, -1)

# Display the original and reflected images using matplotlib
plt.figure(figsize=(12, 6))

# Original Image
plt.subplot(1, 4, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

# Reflected Image - Horizontal
plt.subplot(1, 4, 2)
plt.imshow(cv2.cvtColor(reflected_image_horizontal, cv2.COLOR_BGR2RGB))
plt.title('Horizontal Reflection')
plt.axis('off')

# Reflected Image - Vertical
plt.subplot(1, 4, 3)
plt.imshow(cv2.cvtColor(reflected_image_vertical, cv2.COLOR_BGR2RGB))
plt.title('Vertical Reflection')
plt.axis('off')

# Reflected Image - Both Horizontal and Vertical
plt.subplot(1, 4, 4)
plt.imshow(cv2.cvtColor(reflected_image_both, cv2.COLOR_BGR2RGB))
plt.title('Both Horizontal and Vertical Reflection')
plt.axis('off')

plt.show()


# In[14]:


import cv2
import numpy as np
from matplotlib import pyplot as plt

# Load the image
image_path =  r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"# Change to your image path
image = cv2.imread(image_path)

# Define the shearing parameters
shear_factor_x = 0.5  # Horizontal shear factor
shear_factor_y = 0.5  # Vertical shear factor

# Get image dimensions
height, width = image.shape[:2]

# Define the shearing matrices
shear_matrix_x = np.float32([[1, shear_factor_x, 0],
                             [0, 1,             0],
                             [0, 0,             1]])

shear_matrix_y = np.float32([[1,             0, 0],
                             [shear_factor_y, 1, 0],
                             [0,             0, 1]])

# Apply the shearing transformation
sheared_image_x = cv2.warpPerspective(image, shear_matrix_x, (width, height))
sheared_image_y = cv2.warpPerspective(image, shear_matrix_y, (width, height))

# Display the original and sheared images
plt.figure(figsize=(10, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(sheared_image_x, cv2.COLOR_BGR2RGB))
plt.title('Horizontally Sheared Image')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(sheared_image_y, cv2.COLOR_BGR2RGB))
plt.title('Vertically Sheared Image')
plt.axis('off')

plt.show()


# In[15]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the two images
image_path1 = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"  # Change to your image1 path
image_path2 = r"C:\Users\poorn\OneDrive\Pictures\pic1.jpg" # Change to your image2 path

image1 = cv2.imread(image_path1)
image2 = cv2.imread(image_path2)

# Resize images to the same dimensions (optional, depending on your images)
image1 = cv2.resize(image1, (image2.shape[1], image2.shape[0]))

# Perform logical operations
logical_and = cv2.bitwise_and(image1, image2)
logical_or = cv2.bitwise_or(image1, image2)
logical_xor = cv2.bitwise_xor(image1, image2)
logical_not_image1 = cv2.bitwise_not(image1)
logical_not_image2 = cv2.bitwise_not(image2)

# Display the original and logical operation results using matplotlib
plt.figure(figsize=(15, 10))

# Original Image 1
plt.subplot(2, 3, 1)
plt.imshow(cv2.cvtColor(image1, cv2.COLOR_BGR2RGB))
plt.title('Image 1')
plt.axis('off')

# Original Image 2
plt.subplot(2, 3, 2)
plt.imshow(cv2.cvtColor(image2, cv2.COLOR_BGR2RGB))
plt.title('Image 2')
plt.axis('off')

# Logical AND
plt.subplot(2, 3, 3)
plt.imshow(cv2.cvtColor(logical_and, cv2.COLOR_BGR2RGB))
plt.title('Logical AND')
plt.axis('off')

# Logical OR
plt.subplot(2, 3, 4)
plt.imshow(cv2.cvtColor(logical_or, cv2.COLOR_BGR2RGB))
plt.title('Logical OR')
plt.axis('off')

# Logical XOR
plt.subplot(2, 3, 5)
plt.imshow(cv2.cvtColor(logical_xor, cv2.COLOR_BGR2RGB))
plt.title('Logical XOR')
plt.axis('off')

# Logical NOT Image 1
plt.subplot(2, 3, 6)
plt.imshow(cv2.cvtColor(logical_not_image1, cv2.COLOR_BGR2RGB))
plt.title('Logical NOT Image 1')
plt.axis('off')

plt.show()


# In[16]:


import cv2
import numpy as np
from matplotlib import pyplot as plt

# Load the image
image_path =    r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"# Change to your image path
image = cv2.imread(image_path)

# Define the desired dimensions for resizing
new_width = 400
new_height = 300

# Resize the image using different interpolation methods
nearest_neighbor = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
bilinear = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
bicubic = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
lanczos = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)

# Display the original and resized images
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(cv2.cvtColor(nearest_neighbor, cv2.COLOR_BGR2RGB))
plt.title('Nearest Neighbor')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(cv2.cvtColor(bilinear, cv2.COLOR_BGR2RGB))
plt.title('Bilinear')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(cv2.cvtColor(bicubic, cv2.COLOR_BGR2RGB))
plt.title('Bicubic')
plt.axis('off')


plt.tight_layout()
plt.show()


# In[17]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"  # Change to your image path
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Read the image in grayscale

# Histogram equalization
equalized_image = cv2.equalizeHist(image)

# Contrast stretching (normalize the image intensity to the full range [0, 255])
min_intensity = np.min(image)
max_intensity = np.max(image)
stretched_image = (255 * (image - min_intensity) / (max_intensity - min_intensity)).astype(np.uint8)

# Display the original and enhanced images
plt.figure(figsize=(10, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(equalized_image, cmap='gray')
plt.title('Histogram Equalization')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(stretched_image, cmap='gray')
plt.title('Contrast Stretching')
plt.axis('off')

plt.show()


# In[18]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"  # Change to your image path
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Read the image in grayscale

# Add a small constant value to avoid zero values
epsilon = 1e-6
image_log = np.log(image + epsilon)

# Inverse Logarithm Transformation
inverse_log_transformed = image_log

# Power Law (Gamma) Transformation
gamma = 0.5  # Adjust gamma value as needed
power_law_transformed = np.power(image, gamma)

# Identity Transformation (No Change)
identity_transformed = image

# Negative Transformation
negative_transformed = 255 - image

# Nth Root Transformation
n = 4  # Adjust the nth root value as needed
nth_root_transformed = np.power(image / 255.0, 1/n) * 255.0

# Display the images
plt.figure(figsize=(15, 5))

plt.subplot(1, 5, 1)
plt.imshow(inverse_log_transformed, cmap='gray')
plt.title('Inverse Logarithm')
plt.axis('off')

plt.subplot(1, 5, 2)
plt.imshow(power_law_transformed, cmap='gray')
plt.title('Power Law (Gamma)')
plt.axis('off')

plt.subplot(1, 5, 3)
plt.imshow(identity_transformed, cmap='gray')
plt.title('Identity Transformation')
plt.axis('off')

plt.subplot(1, 5, 4)
plt.imshow(negative_transformed, cmap='gray')
plt.title('Negative Transformation')
plt.axis('off')

plt.subplot(1, 5, 5)
plt.imshow(nth_root_transformed, cmap='gray')
plt.title('Nth Root Transformation')
plt.axis('off')

plt.show()


# In[19]:


import numpy as np
import cv2
import matplotlib.pyplot as plt

def log_transform(image, c):
    # Apply log transformation
    result = c * np.log1p(image)
    # Normalize the result to be in the range [0, 255]
    result = (result - np.min(result)) / (np.max(result) - np.min(result)) * 255
    # Convert the result to uint8
    result = np.uint8(result)
    return result

# Read the image
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg", 0)  # Read image as grayscale

# Define the constant c (adjust as needed)
c = 1

# Perform log transformation
enhanced_image = log_transform(image, c)

# Plot original and enhanced images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title('Original Image')
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title('Log Transformation')
plt.imshow(enhanced_image, cmap='gray')
plt.axis('off')

plt.show()


# In[20]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

def histogram_equalization(image):
    # Convert image to grayscale if it's not already
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Calculate histogram
    hist, bins = np.histogram(gray.flatten(), 256, [0, 256])
    
    # Calculate cumulative distribution function (CDF)
    cdf = hist.cumsum()
    
    # Normalize CDF
    cdf_normalized = cdf * hist.max() / cdf.max()
    
    # Create lookup table
    lut = np.interp(gray.flatten(), bins[:-1], cdf_normalized)
    
    # Apply lookup table to get equalized image
    equalized_image = lut.reshape(gray.shape).astype(np.uint8)
    
    return equalized_image

# Load an image
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg")

# Perform histogram equalization
equalized_image = histogram_equalization(image)

# Display original and equalized images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(equalized_image, cmap='gray')
plt.title('Equalized Image')
plt.axis('off')

plt.show()


# In[21]:


#Image Smoothing
import cv2
import matplotlib.pyplot as plt

# Load the image
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg")

# Apply Gaussian blur
blurred_image = cv2.GaussianBlur(image, (5, 5), 0)

# Display the original and blurred images
plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(blurred_image, cv2.COLOR_BGR2RGB))
plt.title('Blurred Image')
plt.axis('off')

# Show the plot
plt.show()


# In[22]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

def ideal_low_pass_filter(image, d0):
    # Convert image to frequency domain
    f_image = np.fft.fft2(image)
    f_shift = np.fft.fftshift(f_image)
    
    # Create ideal low-pass filter mask
    rows, cols = image.shape
    crow, ccol = rows // 2 , cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    for i in range(rows):
        for j in range(cols):
            if np.sqrt((i - crow)**2 + (j - ccol)**2) <= d0:
                mask[i, j] = 1
                
    # Apply the mask
    f_shift = f_shift * mask
    
    # Convert back to spatial domain
    f_ishift = np.fft.ifftshift(f_shift)
    ideal_filtered_image = np.fft.ifft2(f_ishift)
    ideal_filtered_image = np.abs(ideal_filtered_image)
    
    return ideal_filtered_image

def butterworth_low_pass_filter(image, d0, n):
    # Convert image to frequency domain
    f_image = np.fft.fft2(image)
    f_shift = np.fft.fftshift(f_image)
    
    # Create Butterworth low-pass filter mask
    rows, cols = image.shape
    crow, ccol = rows // 2 , cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    for i in range(rows):
        for j in range(cols):
            mask[i, j] = 1 / (1 + (np.sqrt((i - crow)**2 + (j - ccol)**2) / d0)**(2 * n))
    
    # Apply the mask
    f_shift = f_shift * mask
    
    # Convert back to spatial domain
    f_ishift = np.fft.ifftshift(f_shift)
    butterworth_filtered_image = np.fft.ifft2(f_ishift)
    butterworth_filtered_image = np.abs(butterworth_filtered_image)
    
    return butterworth_filtered_image

def gaussian_low_pass_filter(image, d0):
    # Convert image to frequency domain
    f_image = np.fft.fft2(image)
    f_shift = np.fft.fftshift(f_image)
    
    # Create Gaussian low-pass filter mask
    rows, cols = image.shape
    crow, ccol = rows // 2 , cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    for i in range(rows):
        for j in range(cols):
            mask[i, j] = np.exp(-((i - crow)**2 + (j - ccol)**2) / (2 * d0**2))
    
    # Apply the mask
    f_shift = f_shift * mask
    
    # Convert back to spatial domain
    f_ishift = np.fft.ifftshift(f_shift)
    gaussian_filtered_image = np.fft.ifft2(f_ishift)
    gaussian_filtered_image = np.abs(gaussian_filtered_image)
    
    return gaussian_filtered_image

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Set cutoff frequency and filter order
d0 = 30
n = 2

# Apply ideal low-pass filter
ideal_filtered_image = ideal_low_pass_filter(image, d0)

# Apply Butterworth low-pass filter
butterworth_filtered_image = butterworth_low_pass_filter(image, d0, n)

# Apply Gaussian low-pass filter
gaussian_filtered_image = gaussian_low_pass_filter(image, d0)

# Plot the original and filtered images
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(ideal_filtered_image, cmap='gray')
plt.title('Ideal Low-Pass Filtered Image')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(butterworth_filtered_image, cmap='gray')
plt.title('Butterworth Low-Pass Filtered Image')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(gaussian_filtered_image, cmap='gray')
plt.title('Gaussian Low-Pass Filtered Image')
plt.axis('off')

plt.show()


# In[23]:


#High-Pass Filtering (Sharpening) Image Enhancement
import cv2
import numpy as np
import matplotlib.pyplot as plt

def ideal_high_pass_filter(image, cutoff_freq):
    # Compute the Fourier Transform
    f_transform = np.fft.fft2(image)
    
    # Shift the zero-frequency component to the center
    f_transform_shifted = np.fft.fftshift(f_transform)
    
    # Create the ideal high-pass filter mask
    rows, cols = image.shape
    center_row, center_col = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    for i in range(rows):
        for j in range(cols):
            dist = np.sqrt((i - center_row) ** 2 + (j - center_col) ** 2)
            if dist > cutoff_freq:
                mask[i, j] = 1
    
    # Apply the high-pass filter
    f_transform_shifted = f_transform_shifted * mask
    
    # Shift the zero-frequency component back to the corner
    f_transform_shifted = np.fft.ifftshift(f_transform_shifted)
    
    # Compute the inverse Fourier Transform
    filtered_image = np.fft.ifft2(f_transform_shifted)
    filtered_image = np.abs(filtered_image)
    
    return filtered_image

def butterworth_high_pass_filter(image, cutoff_freq, order):
    # Compute the Fourier Transform
    f_transform = np.fft.fft2(image)
    
    # Shift the zero-frequency component to the center
    f_transform_shifted = np.fft.fftshift(f_transform)
    
    # Create the Butterworth high-pass filter mask
    rows, cols = image.shape
    center_row, center_col = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.float32)
    for i in range(rows):
        for j in range(cols):
            dist = np.sqrt((i - center_row) ** 2 + (j - center_col) ** 2)
            mask[i, j] = 1 / (1 + (dist / cutoff_freq) ** (2 * order))
    
    # Apply the high-pass filter
    f_transform_shifted = f_transform_shifted * mask
    
    # Shift the zero-frequency component back to the corner
    f_transform_shifted = np.fft.ifftshift(f_transform_shifted)
    
    # Compute the inverse Fourier Transform
    filtered_image = np.fft.ifft2(f_transform_shifted)
    filtered_image = np.abs(filtered_image)
    
    return filtered_image

def gaussian_high_pass_filter(image, cutoff_freq):
    # Compute the Fourier Transform
    f_transform = np.fft.fft2(image)
    
    # Shift the zero-frequency component to the center
    f_transform_shifted = np.fft.fftshift(f_transform)
    
    # Create the Gaussian high-pass filter mask
    rows, cols = image.shape
    center_row, center_col = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.float32)
    for i in range(rows):
        for j in range(cols):
            dist = np.sqrt((i - center_row) ** 2 + (j - center_col) ** 2)
            mask[i, j] = 1 - np.exp(-(dist ** 2) / (2 * (cutoff_freq ** 2)))
    
    # Apply the high-pass filter
    f_transform_shifted = f_transform_shifted * mask
    
    # Shift the zero-frequency component back to the corner
    f_transform_shifted = np.fft.ifftshift(f_transform_shifted)
    
    # Compute the inverse Fourier Transform
    filtered_image = np.fft.ifft2(f_transform_shifted)
    filtered_image = np.abs(filtered_image)
    
    return filtered_image

# Load the image
image_path =r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Define parameters
cutoff_freq = 30
order = 2

# Apply Ideal high-pass filter
ideal_filtered_image = ideal_high_pass_filter(image, cutoff_freq)

# Apply Butterworth high-pass filter
butterworth_filtered_image = butterworth_high_pass_filter(image, cutoff_freq, order)

# Apply Gaussian high-pass filter
gaussian_filtered_image = gaussian_high_pass_filter(image, cutoff_freq)

# Plot the original and filtered images
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(ideal_filtered_image, cmap='gray')
plt.title('Ideal High-pass Filter')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(butterworth_filtered_image, cmap='gray')
plt.title('Butterworth High-pass Filter')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(gaussian_filtered_image, cmap='gray')
plt.title('Gaussian High-pass Filter')
plt.axis('off')

plt.show()


# In[24]:


#FIRST ORDER DERIVATIVE
#ROBERT FILTERING
import cv2
import numpy as np
import matplotlib.pyplot as plt

def robert_filter(image):
    # Convert image to float32 for compatibility
    image = np.float32(image)

    # Define Robert kernels
    roberts_x = np.array([[1, 0], [0, -1]])
    roberts_y = np.array([[0, 1], [-1, 0]])

    # Convolve the image with the Robert kernels
    gradient_x = cv2.filter2D(image, -1, roberts_x)
    gradient_y = cv2.filter2D(image, -1, roberts_y)

    # Compute the magnitude of gradients
    gradient_magnitude = np.sqrt(np.square(gradient_x) + np.square(gradient_y))

    return gradient_magnitude

# Load the image
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg", cv2.IMREAD_GRAYSCALE)

# Apply Robert filter
robert_filtered = robert_filter(image)

# Display the original and filtered images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(robert_filtered, cmap='gray', vmin=0, vmax=255)  # Ensure correct data range for display
plt.title('Robert Filtered Image')
plt.axis('off')

# Show the plot
plt.show()


# In[25]:


import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from scipy.signal import convolve2d

def prewitt_filter(image):
    # Convert image to grayscale if it's not already
    if len(image.shape) > 2:
        gray_image = np.dot(image[...,:3], [0.2989, 0.5870, 0.1140])
    else:
        gray_image = image

    # Apply Prewitt kernels
    kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])

    # Convolve the image with Prewitt kernels
    gradient_x = np.abs(convolve2d(gray_image, kernel_x, mode='same'))
    gradient_y = np.abs(convolve2d(gray_image, kernel_y, mode='same'))

    # Compute the magnitude of gradients
    gradient_magnitude = np.sqrt(np.square(gradient_x) + np.square(gradient_y))

    return gradient_magnitude

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"
image = np.array(Image.open(image_path))

# Apply Prewitt filter
prewitt_filtered = prewitt_filter(image)

# Plot the original and filtered images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(prewitt_filtered.astype(np.uint8), cmap='gray')
plt.title('Prewitt Filtered Image')
plt.axis('off')

plt.show()


# In[26]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

def sobel_filter(image):
    # Convert image to grayscale if it's not already
    if len(image.shape) > 2:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = image

    # Apply Sobel filter in x-direction
    sobel_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)

    # Apply Sobel filter in y-direction
    sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)

    # Compute the magnitude of gradients
    gradient_magnitude = np.sqrt(np.square(sobel_x) + np.square(sobel_y))

    return gradient_magnitude

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"
image = cv2.imread(image_path)

# Apply Sobel filter
sobel_filtered = sobel_filter(image)

# Plot the original and filtered images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(sobel_filtered, cmap='gray')
plt.title('Sobel Filtered Image')
plt.axis('off')

plt.show()


# In[27]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

def laplacian_filter(image):
    # Convert image to grayscale if it's not already
    if len(image.shape) > 2:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = image

    # Apply Laplacian filter
    laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)

    return laplacian

# Load the image
image_path =  r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"
image = cv2.imread(image_path)

# Apply Laplacian filter
laplacian_filtered = laplacian_filter(image)

# Plot the original and filtered images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(laplacian_filtered, cmap='gray')
plt.title('Laplacian Filtered Image')
plt.axis('off')

plt.show()


# In[28]:


import cv2
import matplotlib.pyplot as plt

def apply_canny(image, min_threshold, max_threshold):
    # Convert image to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
    
    # Apply Canny edge detector
    edges = cv2.Canny(blurred_image, min_threshold, max_threshold)
    
    return edges

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"
image = cv2.imread(image_path)

# Set Canny thresholds
min_threshold = 50
max_threshold = 150

# Apply Canny edge detector
edges = apply_canny(image, min_threshold, max_threshold)

# Plot the original and Canny edge detected images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(edges, cmap='gray')
plt.title('Canny Edge Detected Image')
plt.axis('off')

plt.show()


# In[29]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

def apply_morphological_operations(image):
    # Convert image to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Thresholding
    _, thresholded_image = cv2.threshold(gray_image, 127, 255, cv2.THRESH_BINARY)
    
    # Define structuring element (kernel)
    kernel = np.ones((5, 5), np.uint8)
    
    # Apply morphological operations
    # Erosion
    erosion = cv2.erode(thresholded_image, kernel, iterations=1)
    
    # Dilation
    dilation = cv2.dilate(thresholded_image, kernel, iterations=1)
    
    # Opening (Erosion followed by Dilation)
    opening = cv2.morphologyEx(thresholded_image, cv2.MORPH_OPEN, kernel)
    
    # Closing (Dilation followed by Erosion)
    closing = cv2.morphologyEx(thresholded_image, cv2.MORPH_CLOSE, kernel)
    
    return erosion, dilation, opening, closing

# Load the image
image_path = r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"
image = cv2.imread(image_path)

# Apply morphological operations
erosion, dilation, opening, closing = apply_morphological_operations(image)

# Plot the original and morphological operation results
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(erosion, cmap='gray')
plt.title('Erosion')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(dilation, cmap='gray')
plt.title('Dilation')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(opening, cmap='gray')
plt.title('Opening')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(closing, cmap='gray')
plt.title('Closing')
plt.axis('off')

plt.show()


# In[ ]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

def region_growing(image, seed_point, threshold):
    # Initialize the region mask
    rows, cols = image.shape
    region_mask = np.zeros_like(image, dtype=np.uint8)
    
    # Define the connectivity (8-connectivity)
    connectivity = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    
    # Initialize the queue with the seed point
    queue = [seed_point]
    
    # Perform region growing
    while queue:
        # Pop the first element from the queue
        current_point = queue.pop(0)
        region_mask[current_point[0], current_point[1]] = 255
        
        # Check the neighbors of the current point
        for dx, dy in connectivity:
            x, y = current_point[0] + dx, current_point[1] + dy
            
            # Check if the neighbor is within the image bounds
            if 0 <= x < rows and 0 <= y < cols:
                # Check if the neighbor is not already visited and below the threshold
                if region_mask[x, y] == 0 and abs(int(image[x, y]) - int(image[current_point])) < threshold:
                    # Add the neighbor to the region and queue
                    queue.append((x, y))
    
    return region_mask

def region_splitting_and_merging(image, min_region_size, threshold):
    # Initialize the region mask
    rows, cols = image.shape
    region_mask = np.zeros_like(image, dtype=np.uint8)
    
    # Define the initial region
    region_label = 1
    regions = {}
    
    # Initialize the queue with the entire image
    queue = [(0, 0, rows-1, cols-1)]
    
    # Perform region splitting and merging
    while queue:
        # Pop the first element from the queue
        x_start, y_start, x_end, y_end = queue.pop(0)
        
        # Calculate the mean intensity of the region
        region_mean = np.mean(image[x_start:x_end+1, y_start:y_end+1])
        
        # Check if the region is homogeneous
        if (x_end - x_start + 1) * (y_end - y_start + 1) <= min_region_size or            np.max(image[x_start:x_end+1, y_start:y_end+1]) - np.min(image[x_start:x_end+1, y_start:y_end+1]) <= threshold:
            # Assign the label to the region
            for i in range(x_start, x_end+1):
                for j in range(y_start, y_end+1):
                    region_mask[i, j] = region_label
            regions[region_label] = (x_start, y_start, x_end, y_end)
            region_label += 1
        else:
            # Split the region into quadrants
            mid_x, mid_y = (x_start + x_end) // 2, (y_start + y_end) // 2
            queue.extend([
                (x_start, y_start, mid_x, mid_y),
                (x_start, mid_y+1, mid_x, y_end),
                (mid_x+1, y_start, x_end, mid_y),
                (mid_x+1, mid_y+1, x_end, y_end)
            ])
    
    return region_mask, regions

# Load the image
image_path =  r"C:\Users\poorn\OneDrive\Pictures\pic.jpg"
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Region growing parameters
seed_point = (50, 50)
threshold = 20

# Perform region growing
region_grown = region_growing(image, seed_point, threshold)

# Region splitting and merging parameters
min_region_size = 100
threshold = 20

# Perform region splitting and merging
region_split_merged, regions = region_splitting_and_merging(image, min_region_size, threshold)

# Plot the original image and segmented images
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('on')

plt.subplot(1, 3, 2)
plt.imshow(region_grown, cmap='gray')
plt.title('Region Growing')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(region_split_merged, cmap='jet')
plt.title('Region Splitting and Merging')
plt.axis('on')

plt.show()


# In[ ]:


import numpy as np
import cv2
import matplotlib.pyplot as plt

def contrast_stretching(image, r1, s1, r2, s2):
    # Initialize output image
    result = np.copy(image)
    # Apply contrast stretching transformation
    result[image < r1] = image[image < r1] * (s1 / r1)
    result[(image >= r1) & (image < r2)] = s1 + (image[(image >= r1) & (image < r2)] - r1) * ((s2 - s1) / (r2 - r1))
    result[image >= r2] = s2 + (image[image >= r2] - r2) * ((255 - s2) / (255 - r2))
    return result

def gray_level_slicing(image, min_intensity, max_intensity):
    # Initialize output image
    result = np.copy(image)
    # Apply gray level slicing transformation
    result[(image >= min_intensity) & (image <= max_intensity)] = 255
    return result

def bit_plane_slicing(image, bit_plane):
    # Initialize output image
    result = np.zeros_like(image)
    # Apply bit plane slicing transformation
    result = np.bitwise_and(image, 2**bit_plane)
    return result

# Read the image
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg", 0)  # Read image as grayscale

# Perform Contrast Stretching
r1, s1 = 70, 0
r2, s2 = 200, 255
contrast_stretched_image = contrast_stretching(image, r1, s1, r2, s2)

# Perform Gray Level Slicing
min_intensity, max_intensity = 100, 200
gray_level_sliced_image = gray_level_slicing(image, min_intensity, max_intensity)

# Perform Bit Plane Slicing
bit_plane = 7
bit_plane_sliced_image = bit_plane_slicing(image, bit_plane)

# Plot original and transformed images
plt.figure(figsize=(15, 5))

plt.subplot(1, 4, 1)
plt.title('Original Image')
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.title('Contrast Stretched')
plt.imshow(contrast_stretched_image, cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.title('Gray Level Sliced')
plt.imshow(gray_level_sliced_image, cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.title('Bit Plane Sliced')
plt.imshow(bit_plane_sliced_image, cmap='gray')
plt.axis('off')

plt.show()


# In[ ]:


import cv2
import matplotlib.pyplot as plt

# Read an image
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg")

# Apply average filtering (3x3 kernel)
average_filtered_image = cv2.blur(image, (3, 3))

# Apply weighted average filtering (3x3 kernel)
kernel = np.array([[1, 2, 1],
                   [2, 4, 2],
                   [1, 2, 1]]) / 16.0
weighted_average_filtered_image = cv2.filter2D(image, -1, kernel)

# Plot the images using Matplotlib
plt.figure(figsize=(10, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(average_filtered_image, cv2.COLOR_BGR2RGB))
plt.title('Average Filtered Image')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(weighted_average_filtered_image, cv2.COLOR_BGR2RGB))
plt.title('Weighted Average Filtered Image')
plt.axis('off')

plt.show()


# In[ ]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the image
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg")

# Define kernel size for filtering
kernel_size = 5

# Define the kernel for average filtering (all elements are equal weights)
kernel_average = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)

# Apply average filtering
average_filtered_image = cv2.filter2D(image, -1, kernel_average)

# Define the kernel for weighted average filtering
kernel_weighted_average = np.array([[1, 2, 1],
                                    [2, 4, 2],
                                    [1, 2, 1]], dtype=np.float32) / 16.0

# Apply weighted average filtering
weighted_average_filtered_image = cv2.filter2D(image, -1, kernel_weighted_average)

# Plot the images using Matplotlib
plt.figure(figsize=(10, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(average_filtered_image, cv2.COLOR_BGR2RGB))
plt.title('Average Filtered Image')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(weighted_average_filtered_image, cv2.COLOR_BGR2RGB))
plt.title('Weighted Average Filtered Image')
plt.axis('off')

plt.show()


# In[ ]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read grayscale image
gray_image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic1.jpg", cv2.IMREAD_GRAYSCALE)

# Define kernel size for filtering
kernel_size = 5

# Perform average filtering
average_filtered_image = cv2.blur(gray_image, (kernel_size, kernel_size))

# Perform weighted average filtering (Gaussian filtering)
sigma = 1.5
weighted_average_filtered_image = cv2.GaussianBlur(gray_image, (kernel_size, kernel_size), sigma)

# Plot the images using Matplotlib
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.imshow(gray_image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(average_filtered_image, cmap='gray')
plt.title('Average Filtered Image')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(weighted_average_filtered_image, cmap='gray')
plt.title('Weighted Average Filtered Image')
plt.axis('off')

plt.show()


# In[ ]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read grayscale image
gray_image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg", cv2.IMREAD_GRAYSCALE)

# Define Positive Laplacian filter (second-order derivative)
laplacian_positive_filter = np.array([[0, 1, 0],
                                      [1, -4, 1],
                                      [0, 1, 0]])

# Define Negative Laplacian filter (second-order derivative)
laplacian_negative_filter = np.array([[0, -1, 0],
                                      [-1, 4, -1],
                                      [0, -1, 0]])

# Perform convolution with Positive Laplacian filter
laplacian_positive_edge = cv2.filter2D(gray_image, -1, laplacian_positive_filter)

# Perform convolution with Negative Laplacian filter
laplacian_negative_edge = cv2.filter2D(gray_image, -1, laplacian_negative_filter)

# Plot the images using Matplotlib
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.imshow(gray_image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(laplacian_positive_edge, cmap='gray')
plt.title('Positive Laplacian Edge')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(laplacian_negative_edge, cmap='gray')
plt.title('Negative Laplacian Edge')
plt.axis('off')

plt.show()


# In[ ]:


import numpy as np
import matplotlib.pyplot as plt

# Create a signal (sine wave)
t = np.linspace(0, 1, 1000, endpoint=False)  # Time vector
f = 5  # Frequency of the sine wave
signal = np.sin(2 * np.pi * f * t)

# Perform 1D Fourier Transform
fft_signal = np.fft.fft(signal)

# Generate frequency axis
freq = np.fft.fftfreq(len(signal))

# Plot the original signal and its Fourier Transform
plt.figure(figsize=(10, 6))
plt.subplot(2, 1, 1)
plt.plot(t, signal)
plt.title('Original Signal')
plt.xlabel('Time')
plt.ylabel('Amplitude')

plt.subplot(2, 1, 2)
plt.plot(freq, np.abs(fft_signal))
plt.title('Fourier Transform')
plt.xlabel('Frequency')
plt.ylabel('Amplitude')
plt.show()


# In[ ]:


import numpy as np
import matplotlib.pyplot as plt

# Create a 2D image (e.g., a checkerboard pattern)
n = 100
x = np.linspace(0, 1, n)
y = np.linspace(0, 1, n)
X, Y = np.meshgrid(x, y)
image = np.sin(2 * np.pi * 5 * X) * np.cos(2 * np.pi * 5 * Y)

# Perform 2D Fourier Transform
fft_image = np.fft.fft2(image)

# Shift the zero-frequency component to the center
fft_image_shifted = np.fft.fftshift(fft_image)

# Generate frequency axes
freq_x = np.fft.fftfreq(n, d=1/n)
freq_y = np.fft.fftfreq(n, d=1/n)

# Plot the original image and its Fourier Transform
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(np.abs(fft_image_shifted), extent=(freq_x.min(), freq_x.max(), freq_y.min(), freq_y.max()))
plt.title('2D Fourier Transform')
plt.xlabel('Frequency (x)')
plt.ylabel('Frequency (y)')
plt.colorbar()
plt.show()


# In[ ]:


import numpy as np
import matplotlib.pyplot as plt
import cv2

# Load the image
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg", cv2.IMREAD_GRAYSCALE)

# Perform 2D Fourier Transform
fft_image = np.fft.fft2(image)

# Shift the zero-frequency component to the center
fft_image_shifted = np.fft.fftshift(fft_image)

# Generate frequency axes
freq_x = np.fft.fftfreq(image.shape[0])
freq_y = np.fft.fftfreq(image.shape[1])

# Plot the original image and its Fourier Transform
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(np.abs(fft_image_shifted), extent=(freq_x.min(), freq_x.max(), freq_y.min(), freq_y.max()))
plt.title('2D Fourier Transform')
plt.xlabel('Frequency (x)')
plt.ylabel('Frequency (y)')
plt.colorbar()
plt.show()


# In[ ]:


import cv2
import numpy as np
from skimage import io, color, filters, segmentation, measure
import matplotlib.pyplot as plt

# Read the image
image = io.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg")

# Convert the image to grayscale
gray_image = color.rgb2gray(image)

# Thresholding
threshold_value = filters.threshold_otsu(gray_image)
binary_image = gray_image > threshold_value

# Region-based segmentation (Connected Component Analysis)
labels = measure.label(binary_image)
regions = measure.regionprops(labels)

# Edge-based segmentation (Canny Edge Detection)
edges = filters.sobel(gray_image)
canny_edges = edges > filters.threshold_otsu(edges)

# Clustering (K-means)
# You can implement K-means clustering using scikit-learn or other libraries

# Watershed segmentation
markers = filters.rank.gradient(gray_image, np.ones((3, 3))) < 10
markers = measure.label(markers)
watershed_labels = segmentation.watershed(edges, markers)

# Plotting the results
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0, 0].imshow(image)
axes[0, 0].set_title('Original Image')
axes[0, 0].axis('off')

axes[0, 1].imshow(binary_image, cmap='gray')
axes[0, 1].set_title('Thresholded')
axes[0, 1].axis('off')

axes[0, 2].imshow(labels, cmap='nipy_spectral')
axes[0, 2].set_title('Region-based')
axes[0, 2].axis('off')

axes[1, 0].imshow(gray_image, cmap='gray')
axes[1, 0].set_title('Grayscale Image')
axes[1, 0].axis('off')

axes[1, 1].imshow(canny_edges, cmap='gray')
axes[1, 1].set_title('Edge-based (Canny)')
axes[1, 1].axis('off')

axes[1, 2].imshow(watershed_labels, cmap='nipy_spectral')
axes[1, 2].set_title('Watershed')
axes[1, 2].axis('off')

plt.tight_layout()
plt.show()


# In[ ]:


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Function to add Gaussian noise to an image
def add_gaussian_noise(image, mean=0, std_dev=25):
    gaussian_noise = np.random.normal(mean, std_dev, image.shape)
    noisy_image = np.clip(image + gaussian_noise, 0, 255).astype(np.uint8)
    return noisy_image

# Function to add Rayleigh noise to an image
def add_rayleigh_noise(image, scale=50):
    rayleigh_noise = np.random.rayleigh(scale, image.shape)
    noisy_image = np.clip(image + rayleigh_noise, 0, 255).astype(np.uint8)
    return noisy_image

# Function to add Erlang (Gamma) noise to an image
def add_erlang_noise(image, shape=3, scale=50):
    erlang_noise = np.random.gamma(shape, scale, image.shape)
    noisy_image = np.clip(image + erlang_noise, 0, 255).astype(np.uint8)
    return noisy_image

# Function to add Exponential noise to an image
def add_exponential_noise(image, scale=50):
    exponential_noise = np.random.exponential(scale, image.shape)
    noisy_image = np.clip(image + exponential_noise, 0, 255).astype(np.uint8)
    return noisy_image

# Function to add Uniform noise to an image
def add_uniform_noise(image, low=0, high=50):
    uniform_noise = np.random.uniform(low, high, image.shape)
    noisy_image = np.clip(image + uniform_noise, 0, 255).astype(np.uint8)
    return noisy_image

# Function to add Salt and Pepper noise to an image
def add_salt_and_pepper_noise(image, salt_vs_pepper=0.5, amount=0.04):
    noisy_image = np.copy(image)
    num_salt = np.ceil(amount * image.size * salt_vs_pepper)
    salt_coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
    noisy_image[salt_coords] = 255

    num_pepper = np.ceil(amount * image.size * (1.0 - salt_vs_pepper))
    pepper_coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape]
    noisy_image[pepper_coords] = 0
    return noisy_image

# Read the original image
image = cv2.imread(r"C:\Users\poorn\OneDrive\Pictures\pic.jpg", cv2.IMREAD_GRAYSCALE)

# Add different types of noise to the image
noisy_image_gaussian = add_gaussian_noise(image)
noisy_image_rayleigh = add_rayleigh_noise(image)
noisy_image_erlang = add_erlang_noise(image)
noisy_image_exponential = add_exponential_noise(image)
noisy_image_uniform = add_uniform_noise(image)
noisy_image_salt_and_pepper = add_salt_and_pepper_noise(image)

# Plot the images
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(noisy_image_gaussian, cmap='gray')
plt.title('Noisy Image (Gaussian)')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(noisy_image_rayleigh, cmap='gray')
plt.title('Noisy Image (Rayleigh)')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(noisy_image_erlang, cmap='gray')
plt.title('Noisy Image (Erlang)')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(noisy_image_exponential, cmap='gray')
plt.title('Noisy Image (Exponential)')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(noisy_image_uniform, cmap='gray')
plt.title('Noisy Image (Uniform)')
plt.axis('off')

plt.show()


# In[ ]:




