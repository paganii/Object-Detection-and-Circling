import cv2
import numpy

img = cv2.imread("dots.png", 1)
print(img.shape)
grayimg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print(img.shape)
blurimg = cv2.blur(grayimg, (3,3)) #what is this double three
print(blurimg)
detectingcircles = cv2.HoughCircles(blurimg, cv2.HOUGH_GRADIENT, 1, 20, param1=50, param2=30, maxRadius = 4)
if detectingcircles is not None:
    print(detectingcircles)
    detectingcircles = np.uint(np.around(detectingcircles))