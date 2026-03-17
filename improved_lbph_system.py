#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进的LBPH人脸识别系统 - 集成多算法融合和误检验证
"""

import cv2
import numpy as np
from multimethod_recognizer import MultialgorithmFaceRecognizer
import pickle
import os


class ImprovedLBPHSystem:
    """改进的LBPH人脸识别系统"""
    
    def __init__(self, model_path='trained_model/lbph_model.yml', 
                 labels_path='trained_model/lbph_labels.pkl'):
        self.model_path = model_path
        self.labels_path = labels_path
        self.recognizer = None
        self.label_dict = {}
        self.confidence_threshold = 110
        
        # 初始化多算法识别器
        self.multi_recognizer = MultialgorithmFaceRecognizer()
        
        # 加载LBPH模型
        self.load_trained_model()
    
    def load_trained_model(self):
        """加载已训练的LBPH模型"""
        try:
            if os.path.exists(self.model_path) and os.path.exists(self.labels_path):
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.read(self.model_path)
                with open(self.labels_path, 'rb') as f:
                    self.label_dict = pickle.load(f)
                self.multi_recognizer.lbph_recognizer = self.recognizer
                print(f"✓ 已加载LBPH模型，包含{len(self.label_dict)}个人")
                return True
        except Exception as e:
            print(f"✗ 加载模型失败: {e}")
        return False
    
    def recognize_with_verification(self, face_roi: np.ndarray, 
                                   detection_strength: float = 0.8) -> tuple:
        """识别人脸，带人脸质量验证
        
        Returns:
            (人名, 综合置信度, 人脸质量, 详细信息)
        """
        # 调整大小
        face_roi = cv2.resize(face_roi, (100, 100))
        
        # 第一步：验证是否是真人脸
        is_real, face_info = self.multi_recognizer.verify_is_real_face(
            face_roi, detection_strength
        )
        
        if not is_real:
            return "非人脸", 255, face_info['quality_score'], {
                'error': '人脸质量过低或不是真人脸',
                'quality': face_info['quality_score'],
                'landmarks': face_info['landmarks_count']
            }
        
        # 第二步：LBPH识别（检查模型是否存在）
        if self.recognizer is None:
            return "未知人物", 200, face_info['quality_score'], {
                'error': '模型未加载',
                'quality': face_info['quality_score']
            }
        
        label, lbph_confidence = self.recognizer.predict(face_roi)
        label = int(label)
        name = self.label_dict.get(label, "未知人物")
        
        # 第三步：返回结果
        return name, lbph_confidence, face_info['quality_score'], {
            'lbph_conf': lbph_confidence,
            'quality': face_info['quality_score'],
            'eye_detected': face_info['eye_detected'],
            'landmarks': face_info['landmarks_count']
        }
    
    def recognize_image_with_verification(self, image_path: str, 
                                         detection_strength: float = 0.8) -> tuple:
        """识别图片中的人脸，带误检验证"""
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return image, []
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 使用双级联检测（同时使用Haar和LBP）
        faces = self.multi_recognizer.dual_cascade_detect(gray)
        
        face_info_list = []
        
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            
            # 使用改进的识别方法
            name, confidence, quality, details = self.recognize_with_verification(
                face_roi, detection_strength
            )
            
            face_info_list.append({
                'name': name,
                'confidence': confidence,
                'quality': quality,
                'details': details,
                'box': (x, y, w, h)
            })
            
            # 绘制结果
            if name == "非人脸":
                # 非人脸，用灰色框
                color = (128, 128, 128)
                label_text = f"误检 (Q:{quality:.0f}%)"
            elif confidence <= self.confidence_threshold:
                # 成功识别
                color = (0, 255, 0)
                label_text = f"{name} ({confidence:.0f})"
            else:
                # 陌生人
                color = (0, 0, 255)
                label_text = f"陌生人 ({confidence:.0f})"
            
            # 绘制框
            cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(image, (x, y+h-35), (x+w, y+h), color, cv2.FILLED)
            
            # 绘制文本
            cv2.putText(image, label_text, (x+6, y+h-8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # 显示质量评分
            quality_text = f"Q:{quality:.0f}%"
            cv2.putText(image, quality_text, (x+6, y+15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
        
        return image, face_info_list
    
    def batch_recognize_with_detailed_report(self, image_dir: str) -> dict:
        """批量识别图片并生成详细报告"""
        results = {
            'total': 0,
            'recognized': 0,
            'strangers': 0,
            'false_detections': 0,
            'low_quality': 0,
            'details': []
        }
        
        if not os.path.exists(image_dir):
            print(f"⚠️  目录不存在: {image_dir}")
            return results
        
        # 遍历目录中的子目录（每个人物）
        for person_name in os.listdir(image_dir):
            person_dir = os.path.join(image_dir, person_name)
            if not os.path.isdir(person_dir):
                continue
            
            print(f"\n处理 {person_name}:")
            
            for filename in os.listdir(person_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_path = os.path.join(person_dir, filename)
                    result_img, face_infos = self.recognize_image_with_verification(image_path)
                    
                    for face_info in face_infos:
                        results['total'] += 1
                        
                        if face_info['name'] == "非人脸":
                            results['false_detections'] += 1
                            status = "❌ 误检"
                        elif face_info['quality'] < 30:
                            results['low_quality'] += 1
                            status = "⚠️  低质量"
                        elif face_info['confidence'] <= self.confidence_threshold:
                            results['recognized'] += 1
                            status = "✓ 识别成功"
                        else:
                            results['strangers'] += 1
                            status = "👤 陌生人"
                        
                        results['details'].append({
                            'image': filename,
                            'name': face_info['name'],
                            'confidence': face_info['confidence'],
                            'quality': face_info['quality']
                        })
                        
                        conf_str = f"{face_info['confidence']:.1f}" if face_info['confidence'] < 255 else "N/A"
                        print(f"  {filename}: {status} (置信度:{conf_str}, 质量:{face_info['quality']:.1f}%)")
        
        return results


# 演示函数
def demo_improved_system():
    """演示改进的识别系统"""
    print("=" * 70)
    print("改进的LBPH人脸识别系统演示")
    print("=" * 70)
    
    system = ImprovedLBPHSystem()
    
    # 测试单张图片
    print("\n📸 测试单张图片识别...")
    print("-" * 70)
    
    test_image = 'faces/李小璐/1.jpg'
    if os.path.exists(test_image):
        result_img, face_infos = system.recognize_image_with_verification(test_image)
        
        print(f"检测到 {len(face_infos)} 个人脸\n")
        
        for i, face_info in enumerate(face_infos, 1):
            print(f"人脸 {i}:")
            print(f"  姓名: {face_info['name']}")
            print(f"  置信度: {face_info['confidence']:.1f}")
            print(f"  质量评分: {face_info['quality']:.1f}%")
            print(f"  眼睛检测: {'✓' if face_info['details'].get('eye_detected') else '✗'}")
            print(f"  关键点: {face_info['details'].get('landmarks', 0)}")
            print()
        
        cv2.imwrite('result_improved.jpg', result_img)
        print("✓ 结果已保存为 result_improved.jpg")
    
    # 批量测试
    print("\n📋 批量识别报告...")
    print("-" * 70)
    
    if os.path.exists('faces'):
        report = system.batch_recognize_with_detailed_report('faces')
        
        print(f"总检测数: {report['total']}")
        print(f"成功识别: {report['recognized']} ({report['recognized']*100/max(1,report['total']):.1f}%)")
        print(f"陌生人: {report['strangers']}")
        print(f"误检数: {report['false_detections']}")
        print(f"低质量: {report['low_quality']}")


if __name__ == "__main__":
    demo_improved_system()
