import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
'''
image = cv.imread("C:/Users/Administrator/Desktop/opencv_pythonProject/image1.jpg")
plt.imshow(image[:, :, ::-1])
plt.title("smallone")
plt.show()
# plt.imshow(image, cmap=plt.cm.gray)
# plt.title("bigone")
# plt.show()

# cv.imshow("image1", image)
# cv.waitKey(0)



img2 = np.zeros((512, 512, 3), np.uint8)
cv.circle(img2, (100, 100), 50, (255, 0, 255), 2)
cv.rectangle(img2, (100, 100), (200, 200), (0, 255, 0), 2)
cv.line(img2, (100, 100), (200, 200), (0, 0, 255), 2)
cv.putText(img2, "Hello", (100, 100), cv.FONT_HERSHEY_SIMPLEX, 1, (155, 155, 55), 2)
plt.imshow(img2[:, :, ::-1])
plt.show()
'''



'''
img3 = np.zeros((512, 512, 3), np.uint8)
# plt.imshow(img3[:, :, ::-1])
# plt.show()
img3[100,100]=(0,0,255)
img3[100,101]=(0,0,255)
plt.imshow(img3[:, :, ::-1])
plt.show()
print(img3[100,100])

print(img3.shape)
print(img3.dtype)
print(img3.size)
'''


'''
# 通道的拆分与合并
# 色彩空间的转换
# 拆分
img4 = cv.imread("C:/Users/Administrator/Desktop/pythonProject/image1.jpg")
plt.imshow(img4[:, :, ::-1])
plt.show()
b,g,r = cv.split(img4)
plt.imshow(b,cmap=plt.cm.gray)
plt.show()
# 合并通道
img5 = cv.merge((b,g,r))
plt.imshow(img5[:, :, ::-1])
plt.show()

# 色彩空间转换
gary = cv.cvtColor(img4,cv.COLOR_BGR2GRAY)
plt.imshow(gary,cmap=plt.cm.gray)
plt.show()

hsv = cv.cvtColor(img4,cv.COLOR_BGR2HSV)
plt.imshow(hsv[:, :, ::-1])
plt.show()
'''


'''
# 图像的混合(带权重)
img6 =np.zeros((403, 605, 3), np.uint8)
img7 = cv.imread("C:/Users/Administrator/Desktop/pythonProject/image1.jpg")
print(img7.shape)
mix = cv.addWeighted(img6, 0.1, img7, 0.9, 0)
plt.imshow(mix[:, :, ::-1])
plt.show()
'''

'''
# 图像的变换
img8 = cv.imread("C:/Users/Administrator/Desktop/pythonProject/image1.jpg")
# 绝对尺寸缩放
rows,cols = img8.shape[:2]
res = cv.resize(img8, (2*cols, 2*rows))
plt.imshow(res[:, :, ::-1])
plt.show()
# 相对尺度缩放
res2 = cv.resize(img8, None, fx=0.5, fy=0.5)
plt.imshow(res2[:, :, ::-1])
plt.show()


# 平移
M = np.float32([[1, 0, 100], [0, 1, 50]])
res3 = cv.warpAffine(img8, M, (cols, rows))
plt.imshow(res3[:, :, ::-1])
plt.show()

# 旋转
M = cv.getRotationMatrix2D((cols/2, rows/2), 45, 0.5)
res4 = cv.warpAffine(img8, M, (cols, rows))
print(M)
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10, 8), dpi=100)
axes[0].imshow(img8[:, :, ::-1])
axes[1].imshow(res4[:, :, ::-1])       # 显示两张图片
plt.show()                             # 显示窗口
'''

'''
# 图像的仿射变换
img9 = cv.imread("C:/Users/Administrator/Desktop/pythonProject/image1.jpg")
rows, cols = img9.shape[:2]
pts1 = np.float32([[50, 50], [200, 50], [50, 200]])  # 变换前三个点
pts2 = np.float32([[100, 100], [200, 50], [100, 200]])      # 变换后三个点
M = cv.getAffineTransform(pts1, pts2)
print(M)
res5 = cv.warpAffine(img9, M, (cols, rows))
plt.imshow(res5[:, :, ::-1])
plt.show()
# 图像的投射变换
pts3 = np.float32([[50, 50], [368, 50], [28, 387], [400, 400]])
pts4 = np.float32([[100, 145], [300, 125], [80, 290], [310, 300]])
M = cv.getPerspectiveTransform(pts3, pts4)
print(M)
res6 = cv.warpPerspective(img9, M, (cols, rows))
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10, 8), dpi=100)
axes[0].imshow(img9[:, :, ::-1])
axes[1].imshow(res6[:, :, ::-1])       # 显示两张图片
plt.show()                             # 显示窗口
'''











# if __name__ == '__main__':
#     print('hallo world')
# print(cv.__version__)
