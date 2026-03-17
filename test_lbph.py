#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
人脸识别系统 - LBPH训练测试脚本
用于测试LBPH算法的训练功能
"""

import cv2
import os
import numpy as np
import pickle

def test_lbph_training():
    """测试LBPH训练功能"""
    train_dir = "faces"
    faces = []
    labels = []
    label_dict = {}
    current_label = 0

    print("开始测试LBPH训练...")

    # 遍历目录中的每个人物文件夹
    for person_name in os.listdir(train_dir):
        person_dir = os.path.join(train_dir, person_name)
        if os.path.isdir(person_dir):
            print(f"正在处理: {person_name}")
            label_dict[current_label] = person_name

            # 遍历该人物的所有图片
            for image_file in os.listdir(person_dir):
                if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_path = os.path.join(person_dir, image_file)

                    # 加载图片并转换为灰度
                    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        print(f"  无法读取图片: {image_file}")
                        continue

                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                    # 检测人脸
                    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                    faces_rect = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

                    if len(faces_rect) > 0:
                        # 使用第一个人脸
                        (x, y, w, h) = faces_rect[0]
                        face_roi = gray[y:y+h, x:x+w]

                        # 调整大小为统一尺寸
                        face_roi = cv2.resize(face_roi, (100, 100))

                        faces.append(face_roi)
                        labels.append(current_label)
                        print(f"  已添加: {image_file}")
                    else:
                        print(f"  未检测到人脸: {image_file}")

            current_label += 1

    if len(faces) > 0:
        print(f"\n共收集到 {len(faces)} 张人脸图片，来自 {len(label_dict)} 个人")

        # 创建LBPH识别器并训练
        lbph_recognizer = cv2.face.LBPHFaceRecognizer_create()
        lbph_recognizer.train(faces, np.array(labels))

        # 保存模型
        os.makedirs("trained_model", exist_ok=True)
        model_path = "trained_model/lbph_model.yml"
        lbph_recognizer.save(model_path)

        # 保存标签字典
        label_path = "trained_model/lbph_labels.pkl"
        with open(label_path, 'wb') as f:
            pickle.dump(label_dict, f)

        print("LBPH模型训练完成！")
        print(f"模型保存至: {model_path}")
        print(f"标签保存至: {label_path}")
        return True
    else:
        print("训练失败：未找到有效的人脸数据")
        return False

if __name__ == "__main__":
    test_lbph_training()