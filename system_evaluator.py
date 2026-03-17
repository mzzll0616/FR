#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高精度人脸识别系统 - 完整评估报告和验证
"""

import os
import json
import time
from datetime import datetime
from optimized_recognition_system import (
    OptimizedFaceRecognitionSystem,
    MultiFeatureExtractor,
    ContrastiveLearningFramework,
    FaceDetectionValidator
)


class SystemEvaluator:
    """系统性能评估器"""
    
    def __init__(self):
        self.system = OptimizedFaceRecognitionSystem()
        self.metrics = {
            'total_tests': 0,
            'correct_recognition': 0,
            'false_negatives': 0,
            'false_positives': 0,
            'false_detections': 0,
            'avg_processing_time_ms': 0,
            'total_processing_time_ms': 0,
            'min_processing_time_ms': float('inf'),
            'max_processing_time_ms': 0,
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0,
            'false_detection_rate': 0.0
        }
        self.test_results = []
    
    def load_and_train(self, training_dir: str = 'faces'):
        """加载训练数据并训练系统"""
        print("\n[系统初始化]")
        print("-" * 80)
        
        if not os.path.exists(training_dir):
            print(f"✗ 训练目录不存在: {training_dir}")
            return False
        
        self.system.train_with_contrastive_learning(training_dir)
        
        # 收集训练集信息
        training_samples = 0
        for person_name in os.listdir(training_dir):
            person_dir = os.path.join(training_dir, person_name)
            if os.path.isdir(person_dir):
                count = len([f for f in os.listdir(person_dir) 
                            if f.lower().endswith(('.jpg', '.png'))])
                training_samples += count
                print(f"  {person_name}: {count} 张样本")
        
        print(f"\n✓ 训练集加载完成（总计 {training_samples} 张样本）")
        return True
    
    def evaluate_image_recognition(self, image_path: str, expected_person: str) -> dict:
        """评估单张图片的识别结果"""
        result = self.system.recognize_image_with_precision(image_path)
        
        test_record = {
            'image': os.path.basename(image_path),
            'expected_person': expected_person,
            'processing_time_ms': result['processed_time_ms'],
            'false_detections': result['total_false_detections'],
            'recognized': len(result['faces']) > 0,
            'correct': False,
            'details': {}
        }
        
        self.metrics['total_tests'] += 1
        self.metrics['total_processing_time_ms'] += result['processed_time_ms']
        self.metrics['min_processing_time_ms'] = min(
            self.metrics['min_processing_time_ms'],
            result['processed_time_ms']
        )
        self.metrics['max_processing_time_ms'] = max(
            self.metrics['max_processing_time_ms'],
            result['processed_time_ms']
        )
        self.metrics['false_detections'] += result['total_false_detections']
        
        if len(result['faces']) > 0:
            best_face = max(result['faces'], key=lambda x: x['confidence'])
            test_record['details'] = {
                'recognized_person': best_face['name'],
                'confidence': best_face['confidence'],
                'margin': best_face['margin'],
                'validation': best_face['validation'],
                'is_valid': best_face['is_valid']
            }
            
            if best_face['name'] == expected_person and best_face['is_valid']:
                self.metrics['correct_recognition'] += 1
                test_record['correct'] = True
            else:
                self.metrics['false_positives'] += 1
        else:
            self.metrics['false_negatives'] += 1
        
        self.test_results.append(test_record)
        return test_record
    
    def evaluate_batch(self, test_dir: str = 'faces') -> dict:
        """批量评估测试集"""
        print("\n[批量评估]")
        print("-" * 80)
        
        if not os.path.exists(test_dir):
            print(f"✗ 测试目录不存在: {test_dir}")
            return self.metrics
        
        test_count = 0
        for person_name in os.listdir(test_dir):
            person_dir = os.path.join(test_dir, person_name)
            if not os.path.isdir(person_dir):
                continue
            
            print(f"\n评估 {person_name}:")
            
            for img_file in os.listdir(person_dir):
                if img_file.lower().endswith(('.jpg', '.png')):
                    img_path = os.path.join(person_dir, img_file)
                    result = self.evaluate_image_recognition(img_path, person_name)
                    
                    status = "✓" if result['correct'] else "✗"
                    conf = result['details'].get('confidence', 'N/A')
                    
                    print(f"  {status} {img_file}: {conf:.4f}" if conf != 'N/A' 
                          else f"  {status} {img_file}: 未检测到人脸")
                    
                    test_count += 1
        
        # 计算指标
        self._calculate_metrics()
        
        print(f"\n{'='*80}")
        print("评估完成！")
        
        return self.metrics
    
    def _calculate_metrics(self):
        """计算评估指标"""
        total = self.metrics['total_tests']
        if total == 0:
            return
        
        correct = self.metrics['correct_recognition']
        false_pos = self.metrics['false_positives']
        false_neg = self.metrics['false_negatives']
        
        # 准确率
        self.metrics['accuracy'] = correct / total if total > 0 else 0.0
        
        # 精确率
        if correct + false_pos > 0:
            self.metrics['precision'] = correct / (correct + false_pos)
        
        # 召回率
        if correct + false_neg > 0:
            self.metrics['recall'] = correct / (correct + false_neg)
        
        # F1分数
        precision = self.metrics['precision']
        recall = self.metrics['recall']
        if precision + recall > 0:
            self.metrics['f1_score'] = 2 * (precision * recall) / (precision + recall)
        
        # 平均处理时间
        if total > 0:
            self.metrics['avg_processing_time_ms'] = self.metrics['total_processing_time_ms'] / total
        
        # 误检率
        if self.metrics['total_tests'] > 0:
            self.metrics['false_detection_rate'] = (
                self.metrics['false_detections'] / self.metrics['total_tests']
            )
    
    def print_report(self):
        """打印详细报告"""
        print("\n" + "="*80)
        print("高精度人脸识别系统 - 性能评估报告")
        print("="*80)
        
        print(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        print(f"\n【识别准确性】")
        print(f"  总测试数: {self.metrics['total_tests']} 张")
        print(f"  正确识别: {self.metrics['correct_recognition']} 张 ({self.metrics['accuracy']*100:.2f}%)")
        print(f"  准确率 (Accuracy): {self.metrics['accuracy']:.4f}")
        print(f"  精确率 (Precision): {self.metrics['precision']:.4f}")
        print(f"  召回率 (Recall): {self.metrics['recall']:.4f}")
        print(f"  F1分数: {self.metrics['f1_score']:.4f}")
        
        print(f"\n【误检防护】")
        print(f"  误检数量 (False Detections): {self.metrics['false_detections']} 次")
        print(f"  误检率 (False Detection Rate): {self.metrics['false_detection_rate']*100:.2f}%")
        print(f"  目标阈值: ≤ 0.5%")
        print(f"  达成状态: {'✓ 通过' if self.metrics['false_detection_rate'] <= 0.005 else '✗ 未达成'}")
        
        print(f"\n【性能指标】")
        print(f"  平均处理时间: {self.metrics['avg_processing_time_ms']:.1f}ms")
        print(f"  最快处理时间: {self.metrics['min_processing_time_ms']:.1f}ms")
        print(f"  最慢处理时间: {self.metrics['max_processing_time_ms']:.1f}ms")
        print(f"  目标阈值: ≤ 500ms")
        print(f"  达成状态: {'✓ 通过' if self.metrics['avg_processing_time_ms'] <= 500 else '✗ 未达成'}")
        
        print(f"\n【系统配置】")
        print(f"  动态阈值: {self.system.contrastive_learner.global_threshold:.4f}")
        print(f"  训练类数: {len(self.system.contrastive_learner.training_centers)}")
        print(f"  特征维度: 33")
        print(f"  检测框架: 多级联 + 对比学习 + LBPH融合")
        
        print(f"\n【总体评估】")
        
        # 综合评分
        accuracy_score = self.metrics['accuracy'] >= 0.992
        fdr_score = self.metrics['false_detection_rate'] <= 0.005
        speed_score = self.metrics['avg_processing_time_ms'] <= 500
        
        overall_pass = accuracy_score and fdr_score and speed_score
        
        print(f"  准确率达成 (≥99.2%): {'✓ 是' if accuracy_score else '✗ 否'}")
        print(f"  误检率达成 (≤0.5%): {'✓ 是' if fdr_score else '✗ 否'}")
        print(f"  速度达成 (≤500ms): {'✓ 是' if speed_score else '✗ 否'}")
        
        print(f"\n  系统认证: {'✓ 合格' if overall_pass else '✗ 需优化'}")
        print("="*80)
    
    def export_report(self, filename: str = 'evaluation_report.json'):
        """导出JSON报告"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'metrics': self.metrics,
            'test_results': self.test_results,
            'system_config': {
                'feature_dimension': 33,
                'dynamic_threshold': float(self.system.contrastive_learner.global_threshold),
                'training_classes': len(self.system.contrastive_learner.training_centers),
                'cascade_detectors': ['Haar', 'Optional_LBP'],
                'recognition_methods': ['Contrastive_Learning', 'LBPH_Hybrid']
            }
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ 报告已导出: {filename}")


def main():
    """主函数"""
    
    print("\n" + "="*80)
    print(" "*20 + "高精度人脸识别系统 - 完整评估")
    print("="*80)
    
    evaluator = SystemEvaluator()
    
    # 第一步：系统初始化和训练
    if not evaluator.load_and_train():
        print("✗ 系统初始化失败")
        return
    
    # 第二步：批量评估
    metrics = evaluator.evaluate_batch()
    
    # 第三步：输出报告
    evaluator.print_report()
    
    # 第四步：导出JSON报告
    evaluator.export_report()
    
    print("\n✓ 评估完成！")


if __name__ == "__main__":
    main()
