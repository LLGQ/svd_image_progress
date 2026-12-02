import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


# 1. 加载模型文件（确保文件在当前目录或指定正确路径）
model_path = "face_detection_yunet_2026may.onnx"
detector = cv.FaceDetectorYN.create(
    model=model_path,
    config="",
    input_size=(320, 320),  # 初始输入尺寸，后面可以调整
    score_threshold=0.9,     # 置信度阈值，只有高于此值才被认为是人脸
    nms_threshold=0.3,
    top_k=5000
)


# 2. 读取图片
img = cv.imread("C:/Users/Administrator/Desktop/opencv_pythonProject/face2.png")
if img is None:
    print("无法读取图片，请检查路径")
    exit()

# 3. 设置检测器输入尺寸为图片实际大小
h, w = img.shape[:2]
detector.setInputSize((w, h))

# 4. 进行检测
retval, faces = detector.detect(img)
# print(faces)
# print('-----------------'*2)
# print(retval)



# 5. 绘制检测结果
if faces is not None:
    for i, face in enumerate(faces):
        # face 是一个长度为 15 的数组
        # [0]-[1]: 人脸框左上角坐标 (x, y)
        # [2]-[3]: 人脸框宽度和高度 (w, h)
        # [4]-[5]: 右眼坐标
        # [6]-[7]: 左眼坐标
        # [8]-[9]: 鼻尖坐标
        # [10]-[11]: 右嘴角坐标
        # [12]-[13]: 左嘴角坐标
        # [14]: 置信度分数

        x = int(face[0])
        y = int(face[1])
        w_box = int(face[2])
        h_box = int(face[3])

        # 绘制人脸外框（绿色）
        cv.rectangle(img, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)

        # 绘制关键点（蓝色点）
        # 右眼
        cv.circle(img, (int(face[4]), int(face[5])), 2, (255, 0, 0), -1)
        # 左眼
        cv.circle(img, (int(face[6]), int(face[7])), 2, (255, 0, 0), -1)
        # 鼻尖
        cv.circle(img, (int(face[8]), int(face[9])), 2, (255, 0, 0), -1)
        # 右嘴角
        cv.circle(img, (int(face[10]), int(face[11])), 2, (255, 0, 0), -1)
        # 左嘴角
        cv.circle(img, (int(face[12]), int(face[13])), 2, (255, 0, 0), -1)

        # 在框左上角写分数
        cv.putText(img, f"{face[14]:.2f}", (x, y - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


# 6. 使用plt显示结果
plt.imshow(img[:, :, ::-1])
plt.show()




