
import cv2
import numpy as np
import urllib.request

url = ""


# Step 2: Read the image from the web
resp = urllib.request.urlopen(url)
image_data = np.asarray(bytearray(resp.read()), dtype=np.uint8)

# Step 3: Decode the image
img = cv2.imdecode(image_data, cv2.IMREAD_COLOR)  # Use IMREAD_GRAYSCALE for grayscale
h, w, c = img.shape

flat_img = img.reshape(-1)

reshaped = flat_img.reshape((h, w, c))

# Step 4: Show the image
cv2.imshow('Image from Web', img)
cv2.moveWindow('Image from Web', 1920 + 1000, 0)

cv2.waitKey(0)
cv2.destroyAllWindows()