import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

img1 = np.eye(512, 512)
rows = np.random.randint(0, 512, 200)
cols = np.random.randint(0, 512, 200)
img1[rows, cols] = 1
print(img1)
plt.imshow(img1, cmap=plt.cm.gray)
plt.show()
# 膨胀操作
kernel = np.ones((2, 2), np.uint8)
img2 = cv.dilate(img1, kernel, iterations=1)
plt.imshow(img2, cmap=plt.cm.gray)
plt.show()
#  腐蚀操作
kernel = np.ones((3, 3), np.uint8)
img2 = cv.erode(img1, kernel, iterations=1)
plt.imshow(img2, cmap=plt.cm.gray)
plt.show()

# 开运算
img2 = cv.morphologyEx(img1, cv.MORPH_OPEN, kernel)
plt.imshow(img2, cmap=plt.cm.gray)
plt.title("开运算")
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.show()

# 闭运算
img2 = cv.morphologyEx(img1, cv.MORPH_CLOSE, kernel)
plt.imshow(img2, cmap=plt.cm.gray)
plt.title("闭运算")
plt.show()

# 黑帽操作
img2 = cv.morphologyEx(img1, cv.MORPH_BLACKHAT, kernel)
plt.imshow(img2, cmap=plt.cm.gray)
plt.title("黑帽操作")
plt.show()
# 礼帽操作
img2 = cv.morphologyEx(img1, cv.MORPH_TOPHAT, kernel)
plt.imshow(img2, cmap=plt.cm.gray)
plt.title("礼帽操作")
plt.show()

# if __name__ == '__main__':
#     print("hello world")
