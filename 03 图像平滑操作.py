import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
image = cv.imread("C:/Users/Administrator/Desktop/opencv_pythonProject/image1.jpg")
plt.rcParams['font.sans-serif'] = ['SimHei']
# plt.imshow(image[:, :, ::-1])
# plt.title("原始图像")
# plt.show()
# 均值滤波
res1 = cv.blur(image,(5,5))
# plt.imshow(res1[:, :, ::-1])
# plt.title("均值滤波")
# plt.show()

# 中值滤波
res2 = cv.medianBlur(image,5)
# plt.imshow(res2[:, :, ::-1])
# plt.title("中值滤波")
# plt.show()

# 高斯滤波
res3 = cv.GaussianBlur(image,(5,5),0)
# plt.imshow(res3[:, :, ::-1])
# plt.title("高斯滤波")
# plt.show()

# 多个图像合并显示2*2
fig, axs = plt.subplots(2, 2)
axs[0,0].imshow(image[:, :, ::-1])
axs[0,0].set_title("原始图像")
axs[0,1].imshow(res1[:, :, ::-1])
axs[0,1].set_title("均值滤波")
axs[1,0].imshow(res2[:, :, ::-1])
axs[1,0].set_title("中值滤波")
axs[1,1].imshow(res3[:, :, ::-1])
axs[1,1].set_title("高斯滤波")
plt.show()

# 显示灰度直方图
histr = cv.calcHist([image],[0],None,[256],[0,256])
print(histr)
print(histr.shape)
plt.figure(figsize=(10,6),dpi=100)
plt.plot(histr)
plt.grid(True)
plt.show()

# 直方图均衡化
img2 = cv.cvtColor(image,cv.COLOR_BGR2GRAY)
equ = cv.equalizeHist(img2)
plt.title("直方图均衡化后的图像")
plt.imshow(equ,cmap=plt.cm.gray)
plt.show()
histr2 = cv.calcHist([equ],[0],None,[256],[0,256])
plt.figure(figsize=(10,6),dpi=100)
plt.plot(histr2)
plt.show()


# 自适应直方图均衡化
clahe = cv.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))  # 创建CLAHE对象,  clipLimit: 饱和度, tileGridSize: 网格大小
cl1 = clahe.apply(img2)
plt.title("自适应直方图均衡化后的图像")
plt.imshow(cl1,cmap=plt.cm.gray)
plt.show()
histr3 = cv.calcHist([cl1],[0],None,[256],[0,256])
plt.figure(figsize=(10,6),dpi=100)
plt.plot(histr3)
plt.show()











































