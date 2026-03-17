#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import lbph_system
import cv2
import os
import numpy as np

sys = lbph_system.LBPHFaceRecognitionSystem()
print('='*60)
print('LBPH模型诊断')
print('='*60)
print('模型标签字典:', sys.label_dict)
print('模型是否加载:', sys.recognizer is not None)

# 测试用一个训练集中的图片
test_person = '李小璐'
test_dir = os.path.join('faces', test_person)
if os.path.exists(test_dir):
    images = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if images:
        test_image_path = os.path.join(test_dir, images[0])
        print(f'\n用于测试的图片: {test_image_path}')
        
        # 读取并识别
        image = cv2.imdecode(np.fromfile(test_image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces_rect = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
        
        print(f'检测到 {len(faces_rect)} 张人脸')
        
        if len(faces_rect) > 0:
            x, y, w, h = faces_rect[0]
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))
            
            label, confidence = sys.recognizer.predict(face_roi)
            label = int(label)
            confidence = float(confidence)
            
            print(f'\n预测结果:')
            print(f'  - label: {label}')
            print(f'  - confidence: {confidence:.2f}')
            print(f'  - 标签字典: {sys.label_dict}')
            print(f'  - label在字典中吗? {label in sys.label_dict}')
            
            if label in sys.label_dict:
                name = sys.label_dict[label]
                print(f'\n✅ 成功识别为: {name}')
                if confidence < 60:
                    print('✅ 置信度阈值通过 (<60)')
                else:
                    print(f'⚠️  置信度过高 ({confidence:.2f}), 超过阈值60')
            else:
                print(f'\n❌ 错误: label{label}不在字典中!')
        else:
            print('❌ 未检测到人脸')
else:
    print(f'❌ 测试目录不存在: {test_dir}')

print('\n' + '='*60)
