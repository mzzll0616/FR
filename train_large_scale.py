"""
大规模人脸识别模型训练脚本
支持多个数据源:
  1. faces_augmented/ - 增强的原始数据 (3个人, ~240张)
  2. datasets/CASIA-WebFace/ - CASIA数据集 (1000人, ~50万张)
  3. datasets/LFW/ - LFW数据集 (5749人, ~13k张)

使用方法:
    python train_large_scale.py --sources augmented casia lfw
    python train_large_scale.py --sources augmented          (仅用增强数据)
    python train_large_scale.py --sources casia              (仅用CASIA)
    python train_large_scale.py --sample 100                 (每人仅用100张图片加快训练)
"""

import os
import sys
import cv2
import numpy as np
import pickle
import argparse
from pathlib import Path
from datetime import datetime

class LargeScaleLBPHTrainer:
    def __init__(self, model_name="lbph_model_large", sample_limit=None):
        self.model_name = model_name
        self.sample_limit = sample_limit  # 每个人最多N张图片(加快训练)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.label_dict = {}
        self.current_label = 0
        self.trained_model_dir = "trained_model"
        os.makedirs(self.trained_model_dir, exist_ok=True)
    
    def read_image_safe(self, filepath):
        """安全读取中文路径的图片"""
        try:
            with open(filepath, 'rb') as f:
                img_array = np.frombuffer(f.read(), dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img is None:
                return None
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        except Exception as e:
            return None
    
    def has_face(self, gray_img):
        """快速检查是否有正面人脸"""
        try:
            faces = self.cascade.detectMultiScale(
                gray_img, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30)
            )
            return len(faces) > 0 and len(faces) <= 2  # 检测到1-2个脸(避免群体照)
        except:
            return False
    
    def extract_faces(self, gray_img):
        """从图片中提取人脸ROI"""
        try:
            faces = self.cascade.detectMultiScale(
                gray_img, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30)
            )
            rois = []
            for (x, y, w, h) in faces:
                roi = gray_img[y:y+h, x:x+w]
                # 归一化到100x100
                roi = cv2.resize(roi, (100, 100))
                rois.append(roi)
            return rois
        except:
            return []
    
    def process_directory(self, data_dir, verbose=False):
        """处理一个数据目录，返回 [(label, image), ...]"""
        data = []
        skipped = 0
        
        print(f"\n处理目录: {data_dir}")
        print("-" * 60)
        
        person_dirs = sorted([d for d in os.listdir(data_dir) 
                            if os.path.isdir(os.path.join(data_dir, d))])
        
        for idx, person_name in enumerate(person_dirs):
            person_path = os.path.join(data_dir, person_name)
            
            # 分配标签
            if person_name not in self.label_dict:
                self.label_dict[person_name] = self.current_label
                self.current_label += 1
            
            label = self.label_dict[person_name]
            
            # 读取该人的所有图片
            image_count = 0
            valid_count = 0
            
            images = sorted([f for f in os.listdir(person_path) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            
            # 采样限制
            if self.sample_limit and len(images) > self.sample_limit:
                images = np.random.choice(images, self.sample_limit, replace=False)
            
            for filename in images:
                filepath = os.path.join(person_path, filename)
                gray_img = self.read_image_safe(filepath)
                
                if gray_img is None:
                    skipped += 1
                    continue
                
                image_count += 1
                
                # 提取人脸
                rois = self.extract_faces(gray_img)
                if len(rois) > 0:
                    for roi in rois:
                        data.append((label, roi))
                        valid_count += 1
            
            if idx % max(1, len(person_dirs)//10) == 0 or idx == len(person_dirs)-1:
                loaded_count = len(data)
                print(f"  进度: {idx+1}/{len(person_dirs)} | 已加载 {loaded_count} 张图片")
        
        print(f"  总计: 从 {len(person_dirs)} 个人加载了 {len(data)} 张有效图片")
        if skipped > 0:
            print(f"  跳过: {skipped} 张")
        
        return data
    
    def train(self, sources=['augmented']):
        """
        使用多个数据源训练
        sources: ['augmented', 'casia', 'lfw']
        """
        print("\n" + "="*60)
        print("大规模 LBPH 人脸识别模型训练")
        print("="*60)
        
        all_data = []
        data_sources = {
            'augmented': "faces_augmented",
            'casia': "datasets/CASIA-WebFace/organized",
            'lfw': "datasets/LFW/organized",
        }
        
        # 加载数据
        for source in sources:
            if source not in data_sources:
                print(f"✗ 未知数据源: {source}")
                continue
            
            data_dir = data_sources[source]
            
            if not os.path.exists(data_dir):
                print(f"✗ 数据目录不存在: {data_dir}")
                continue
            
            data = self.process_directory(data_dir)
            all_data.extend(data)
        
        if not all_data:
            print("✗ 没有加载到任何数据!")
            return False
        
        print("\n" + "="*60)
        print("开始训练 LBPH 模型...")
        print("="*60)
        print(f"数据统计:")
        print(f"  人物数: {len(self.label_dict)}")
        print(f"  总图片数: {len(all_data)}")
        print(f"  样本采样上限: {self.sample_limit}")
        
        # 分离标签和图片
        labels = [label for label, img in all_data]
        images = [img for label, img in all_data]
        
        # 训练模型
        print(f"\n使用 LBPH 算法训练...")
        print("  (这可能需要几分钟，请稍候...)")
        
        try:
            self.recognizer.train(images, np.array(labels))
            print("✓ 模型训练完成!")
        except Exception as e:
            print(f"✗ 训练失败: {e}")
            return False
        
        # 保存模型
        model_path = os.path.join(self.trained_model_dir, f"{self.model_name}.yml")
        labels_path = os.path.join(self.trained_model_dir, f"{self.model_name}_labels.pkl")
        
        try:
            self.recognizer.save(model_path)
            with open(labels_path, 'wb') as f:
                pickle.dump(self.label_dict, f)
            
            print(f"\n✓ 模型已保存:")
            print(f"  模型: {model_path}")
            print(f"  标签: {labels_path}")
            
            # 显示标签字典的一部分
            print(f"\n标签字典 (前20个):")
            for name, label in sorted(self.label_dict.items(), key=lambda x: x[1])[:20]:
                print(f"  {label}: {name}")
            
            if len(self.label_dict) > 20:
                print(f"  ... 共 {len(self.label_dict)} 个人")
            
            return True
        except Exception as e:
            print(f"✗ 保存失败: {e}")
            return False
    
    def print_summary(self):
        """打印训练总结"""
        print("\n" + "="*60)
        print("训练完成总结")
        print("="*60)
        print(f"模型名: {self.model_name}")
        print(f"人物类别数: {len(self.label_dict)}")
        print(f"模型保存位置: {self.trained_model_dir}/")
        print("\n现在你可以:")
        print("1. 运行: python lbph_system.py")
        print("   使用新训练的模型进行实时识别")
        print("\n2. 修改 lbph_system.py 中的模型路径:")
        print(f"   model_name = '{self.model_name}'")
        print("="*60)


def main():
    parser = argparse.ArgumentParser(description='大规模人脸识别模型训练')
    parser.add_argument('--sources', nargs='+', default=['augmented'], 
                       choices=['augmented', 'casia', 'lfw'],
                       help='数据源: augmented/casia/lfw')
    parser.add_argument('--sample', type=int, default=None,
                       help='每个人最多采样N张图片(加快训练)')
    parser.add_argument('--model-name', default='lbph_model_large',
                       help='模型保存名称')
    
    args = parser.parse_args()
    
    trainer = LargeScaleLBPHTrainer(
        model_name=args.model_name,
        sample_limit=args.sample
    )
    
    success = trainer.train(sources=args.sources)
    if success:
        trainer.print_summary()


if __name__ == "__main__":
    main()
