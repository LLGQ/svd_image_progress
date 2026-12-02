import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

image = cv.imread("C:/Users/Administrator/Desktop/opencv_pythonProject/image1.jpg")

#sobel算子, x和y方向分别计算边缘后，合并
gray = cv.cvtColor(image,cv.COLOR_BGR2GRAY)
soblex = cv.Sobel(gray,cv.CV_64F,1,0,ksize=3)   # 计算x方向梯度,找横线
sobely = cv.Sobel(gray,cv.CV_64F,0,1,ksize=3)   # 计算y方向梯度,找竖线
# ksize改成-1就变成了scharr算子, 比sobel算子更平滑
sobelx1 = cv.convertScaleAbs(soblex)    # 转回uint8类型，并取绝对值
sobely1 = cv.convertScaleAbs(sobely)    # 转回uint8类型，并取绝对值
sobel_combined = cv.addWeighted(sobelx1, 0.5, sobely1, 0.5, 0)   #合并x和y方向的梯度
plt.imshow(sobel_combined,cmap=plt.cm.gray)
plt.show()


# laplacian算子,利用二阶导数，计算图像的梯度的梯度, 找到图像的边缘；噪声敏感, 容易放大噪声
# 可以先用高斯模糊, 再用laplacian算子检测边缘
gray = cv.GaussianBlur(gray, (3,3), 0)
gray = cv.convertScaleAbs(gray)   # 转回uint8类型，并取绝对值
laplacian = cv.Laplacian(gray,cv.CV_64F,ksize=3)
laplacian = cv.convertScaleAbs(laplacian)
plt.imshow(laplacian,cmap=plt.cm.gray)    # 显示图像
plt.show()

# canny算子, 利用梯度信息, 找到图像的边缘
canny = cv.Canny(gray, 50, 150)#高阈值：低阈值一般为=1：3
plt.imshow(canny,cmap=plt.cm.gray)    # 显示图像
plt.show()
















