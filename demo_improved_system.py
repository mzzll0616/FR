#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
改进后的LBPH人脸识别系统演示
展示预处理、质量评估和实时识别的改进
"""

import cv2
import numpy as np
from lbph_system import LBPHFaceRecognitionSystem
import os

def demo_preprocessing():
    """演示预处理效果"""
    print("=" * 60)
    print("演示 1: 预处理效果对比")
    print("=" * 60)
    
    sys = LBPHFaceRecognitionSystem()
    
    # 创建测试图像：模拟低对比度图像
    test_img = np.ones((100, 100), dtype=np.uint8) * 128
    # 添加一些特征
    cv2.circle(test_img, (30, 40), 15, 50, -1)
    cv2.circle(test_img, (70, 40), 15, 50, -1)
    cv2.ellipse(test_img, (50, 70), (20, 10), 0, 0, 360, 100, 2)
    
    # 计算原始质量
    quality_before = sys.get_face_quality_score(test_img)
    print(f"\n原始图像质量: {quality_before:.1f}%")
    
    # 预处理
    processed = sys.preprocess_face(test_img)
    quality_after = sys.get_face_quality_score(processed)
    print(f"处理后质量: {quality_after:.1f}%")
    print(f"改进: {quality_after - quality_before:+.1f}%")
    
    # 显示对比
    comparison = np.hstack([test_img, processed])
    cv2.imwrite('preprocessing_demo.jpg', comparison)
    print("\n预处理对比已保存为 preprocessing_demo.jpg")

def demo_quality_assessment():
    """演示质量评估"""
    print("\n" + "=" * 60)
    print("演示 2: 图像质量评估")
    print("=" * 60)
    
    sys = LBPHFaceRecognitionSystem()
    
    # 加载训练数据中的样本
    sample_faces = []
    faces_dir = 'faces'
    
    for person_name in os.listdir(faces_dir):
        person_path = os.path.join(faces_dir, person_name)
        if os.path.isdir(person_path):
            print(f"\n{person_name} 的图像质量:")
            print("-" * 40)
            for img_file in os.listdir(person_path):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(person_path, img_file)
                    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, (100, 100))
                        quality = sys.get_face_quality_score(img)
                        status = "✓ 优秀" if quality >= 50 else "⚠ 一般" if quality >= 20 else "✗ 差"
                        print(f"  {img_file}: {quality:.1f}% {status}")

def demo_recognition_with_preprocessing():
    """演示使用预处理的识别效果"""
    print("\n" + "=" * 60)
    print("演示 3: 使用预处理的识别效果")
    print("=" * 60)
    
    sys = LBPHFaceRecognitionSystem()
    
    # 加载模型
    if not sys.load_model():
        print("需要先训练模型")
        sys.train_from_directory()
    
    # 测试单张图片
    test_images_dir = 'faces'
    
    for person_name in os.listdir(test_images_dir):
        person_path = os.path.join(test_images_dir, person_name)
        if os.path.isdir(person_path):
            print(f"\n{person_name} 的识别结果:")
            print("-" * 40)
            
            for img_file in os.listdir(person_path)[:2]:  # 只测试前2张
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(person_path, img_file)
                    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    
                    if img is not None:
                        # 使用改进的识别方法
                        label, confidence, quality = sys.recognize_from_roi(img)
                        recognized_name = sys.label_dict.get(label, "未知")
                        
                        is_correct = recognized_name == person_name
                        status = "✓" if is_correct else "✗"
                        
                        print(f"  {img_file}:")
                        print(f"    预测: {recognized_name} {status}")
                        print(f"    置信度: {confidence:.1f}")
                        print(f"    质量: {quality:.1f}%")

def demo_real_time_recognition():
    """演示实时识别"""
    print("\n" + "=" * 60)
    print("演示 4: 实时人脸识别")
    print("=" * 60)
    print("按 'q' 退出...")
    
    sys = LBPHFaceRecognitionSystem()
    
    # 加载模型
    if not sys.load_model():
        print("需要先训练模型")
        return
    
    # 开始实时识别
    sys.start_real_time_recognition()

def main():
    """主演示函数"""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║" + "  改进的LBPH人脸识别系统演示".center(58) + "║")
    print("║" + " " * 58 + "║")
    print("╚" + "=" * 58 + "╝")
    print("\n")
    
    print("可用演示:")
    print("  1. 预处理效果对比")
    print("  2. 图像质量评估")
    print("  3. 使用预处理的识别效果")
    print("  4. 实时人脸识别")
    print("  5. 运行所有演示")
    print("  0. 退出")
    print()
    
    choice = input("请选择演示序号 [0-5]: ").strip()
    
    try:
        if choice == '1':
            demo_preprocessing()
        elif choice == '2':
            demo_quality_assessment()
        elif choice == '3':
            demo_recognition_with_preprocessing()
        elif choice == '4':
            demo_real_time_recognition()
        elif choice == '5':
            demo_preprocessing()
            demo_quality_assessment()
            demo_recognition_with_preprocessing()
            print("\n" + "=" * 60)
            print("静态演示完成！是否继续实时识别演示? (y/n)")
            if input().lower() == 'y':
                demo_real_time_recognition()
        else:
            print("退出")
            return
    
    except Exception as e:
        print(f"演示过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
