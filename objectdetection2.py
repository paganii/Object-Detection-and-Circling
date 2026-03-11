import cv2
import numpy as np

image = cv2.imread("spiderman.png", 1) #read color
print(image.shape)
grayimg = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
print(grayimg.shape) #shape tells the height weight and px of pic
#blurredimg = cv2.blur(grayimg, (3,3))

params = cv2.SimpleBlobDetector_Params()
params.filterByArea = True
params.minArea = 100
params.filterByCircularity = True
params.minCircularity = 0.9
params.filterByConvexity = True
params.minConvexity = 0.2 #irregular shape
params.filterByInertia = True
params.minInertiaRatio = 0.01
detector = cv2.SimpleBlobDetector_create(params)
keypoints = detector.detect(grayimg)
kernel = np.zeros((1,1)) #1 row 1 column
blob = cv2.drawKeypoints(image, keypoints, kernel, (255,255,255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
print(len(keypoints))
cv2.imshow("filteringcircularblob only", blob)
cv2.waitKey(0)