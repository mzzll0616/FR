#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LBPH实时识别调试脚本
用于诊断模型加载和识别问题
"""

import os
import pickle
import cv2
import numpy as np

class LBPHDebugger:
    def __init__(self):
        self.model_path = "trained_model/lbph_model.yml"
        self.labels_path = "trained_model/lbph_labels.pkl"
        self.recognizer = None
        self.label_dict = {}
        
        self.load_model()
    
    def load_model(self):
        """加载模型和标签"""
        print("=" * 60)
        print("模型加载检查")
        print("=" * 60)
        
        if not os.path.exists(self.model_path):
            print(f"❌ 模型文件不存在: {self.model_path}")
            return False
        
        if not os.path.exists(self.labels_path):
            print(f"❌ 标签文件不存在: {self.labels_path}")
            return False
        
        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(self.model_path)
            print(f"✅ 模型已加载: {self.model_path}")
        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            return False
        
        try:
            with open(self.labels_path, 'rb') as f:
                self.label_dict = pickle.load(f)
            print(f"✅ 标签已加载: {self.labels_path}")
            print(f"   标签字典: {self.label_dict}")
        except Exception as e:
            print(f"❌ 加载标签失败: {e}")
            return False
        
        return True
    
    def test_with_image(self, image_path):
        """用静态图片测试识别"""
        print("\n" + "=" * 60)
        print(f"图片测试: {image_path}")
        print("=" * 60)
        
        if not os.path.exists(image_path):
            print(f"❌ 图片不存在: {image_path}")
            return
        
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            print(f"❌ 无法读取图片")
            return
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        faces_rect = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
        print(f"检测到人脸数: {len(faces_rect)}")
        
        for i, (x, y, w, h) in enumerate(faces_rect):
            print(f"\n  人脸 {i+1}:")
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))
            
            label, confidence = self.recognizer.predict(face_roi)
            label = int(label)
            confidence = float(confidence)
            
            print(f"    - 预测label: {label} (类型: {type(label).__name__})")
            print(f"    - 置信度: {confidence:.2f}")
            print(f"    - label_dict: {self.label_dict}")
            print(f"    - label在字典中? {label in self.label_dict}")
            
            if label in self.label_dict:
                name = self.label_dict[label]
                print(f"    ✅ 识别结果: {name}")
            else:
                print(f"    ❌ 未知人脸")
    
    def test_realtime(self):
        """实时摄像头测试"""
        print("\n" + "=" * 60)
        print("实时识别测试 (按'q'退出)")
        print("=" * 60)
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ 无法打开摄像头")
            return
        
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        frame_count = 0
        detection_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
            
            if len(faces) > 0:
                detection_count += 1
            
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (100, 100))
                
                label, confidence = self.recognizer.predict(face_roi)
                label = int(label)
                confidence = float(confidence)
                
                if confidence < 60:
                    name = self.label_dict.get(label, "未知")
                    color = (0, 255, 0)  # 绿色 - 识别成功
                else:
                    name = "未知?"
                    color = (0, 0, 255)  # 红色 - 未识别
                
                display_text = f"{name}:{confidence:.0f}"
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.rectangle(frame, (x, y+h-35), (x+w, y+h), color, cv2.FILLED)
                cv2.putText(frame, display_text, (x+6, y+h-6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)
            
            # 显示统计信息
            stats_text = f"Frame: {frame_count} | Detections: {detection_count}"
            cv2.putText(frame, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('LBPH Real-time Debug', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n总帧数: {frame_count}, 检测到人脸的帧数: {detection_count}")

def main():
    debugger = LBPHDebugger()
    
    if debugger.recognizer is None:
        print("\n⚠️ 请先训练模型!")
        return
    
    print("\n请选择测试模式:")
    print("1. 用本地图片测试")
    print("2. 用摄像头实时测试")
    
    choice = input("输入选择 (1-2): ").strip()
    
    if choice == "1":
        # 测试faces目录中的第一张图片
        test_dir = "faces"
        found = False
        for person_name in os.listdir(test_dir):
            person_dir = os.path.join(test_dir, person_name)
            if os.path.isdir(person_dir):
                for image_file in os.listdir(person_dir):
                    if image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        test_path = os.path.join(person_dir, image_file)
                        debugger.test_with_image(test_path)
                        found = True
                        break
                if found:
                    break
        
        if not found:
            print("❌ 未找到测试图片")
    
    elif choice == "2":
        debugger.test_realtime()
    
    else:
        print("❌ 无效选择")

if __name__ == "__main__":
    main()
