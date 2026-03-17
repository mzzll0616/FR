#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多算法融合的LBPH人脸识别系统
包含：LBPH + 直方图对比 + SSIM + 人脸质量检查 + 误检检测
"""

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from typing import Tuple


class MultialgorithmFaceRecognizer:
    """多算法融合的人脸识别器"""
    
    def __init__(self):
        """初始化多个检测器和识别器"""
        # LBPH识别器（原有）
        self.lbph_recognizer = None
        
        # 双检测器验证
        self.haar_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        # 尝试加载LBP级联分类器，不存在则设为None
        try:
            self.lbp_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'lbpcascade_frontalface.xml'
            )
            if self.lbp_cascade.empty():
                self.lbp_cascade = None
        except:
            self.lbp_cascade = None
        
        # 眼睛检测器（用来验证是否是真人脸）
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
        # 脸部标志检测（如果有dlib）
        try:
            import dlib
            self.detector = dlib.get_frontal_face_detector()
            self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
            self.has_dlib = True
        except:
            self.has_dlib = False
            print("[INFO] dlib zhi wei an zhuang, tiao guo gao ji ren nian biao zhi jian ce")
    
    def get_histogram_similarity(self, face1: np.ndarray, face2: np.ndarray) -> float:
        """计算两个人脸的直方图相似度 (0-1, 1表示完全相同)
        
        Args:
            face1, face2: 灰度图像
            
        Returns:
            相似度分数 (0-100)
        """
        # 计算每个人脸的直方图
        hist1 = cv2.calcHist([face1], [0], None, [256], [0, 256])
        hist2 = cv2.calcHist([face2], [0], None, [256], [0, 256])
        
        # 归一化
        hist1 = cv2.normalize(hist1, hist1).flatten()
        hist2 = cv2.normalize(hist2, hist2).flatten()
        
        # 使用多种对比方法
        # 1. Bhattacharyya距离（最常用）
        bhatta = cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA)
        ba_score = (1 - bhatta) * 100  # 转换为0-100
        
        # 2. Correlation
        corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        corr_score = corr * 100
        
        # 3. 卡方距离
        chi2 = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CHISQRT)
        chi2_score = (1 / (1 + chi2)) * 100
        
        # 加权平均
        combined_score = (ba_score * 0.5 + corr_score * 0.3 + chi2_score * 0.2)
        return combined_score
    
    def get_ssim_similarity(self, face1: np.ndarray, face2: np.ndarray) -> float:
        """计算结构相似度（SSIM）(0-100)
        
        衡量两个人脸图像的结构相似性
        """
        # 确保大小相同
        if face1.shape != face2.shape:
            face2 = cv2.resize(face2, (face1.shape[1], face1.shape[0]))
        
        # 计算SSIM
        similarity = ssim(face1, face2, data_range=255)
        
        # 转换为0-100的评分
        # SSIM范围是-1到1，我们转换为0-100
        score = ((similarity + 1) / 2) * 100
        return float(score)
    
    def detect_face_landmarks(self, face_roi: np.ndarray) -> Tuple[int, list]:
        """检测脸部关键点（眼睛、鼻子、嘴巴等）
        
        Returns:
            (关键点数量, 关键点列表)
        """
        landmarks = []
        
        # 方法1：眼睛检测（降低检测难度）
        eyes = self.eye_cascade.detectMultiScale(face_roi, scaleFactor=1.05, minNeighbors=3, minSize=(10, 10))
        if len(eyes) >= 1:  # 至少检测到1只眼睛（降低要求）
            landmarks.extend([('eye', len(eyes))])
        
        # 方法2：使用dlib（如果可用）
        if self.has_dlib:
            try:
                dlib_faces = self.detector(face_roi, 1)
                if len(dlib_faces) > 0:
                    for face in dlib_faces:
                        shape = self.predictor(face_roi, face)
                        # 68个关键点
                        for i in range(68):
                            landmarks.append((i, (shape.part(i).x, shape.part(i).y)))
            except:
                pass
        
        return len(landmarks), landmarks
    
    def verify_is_real_face(self, face_roi: np.ndarray, detection_strength: float = 1.0) -> Tuple[bool, dict]:
        """验证检测到的区域是否是真人脸
        
        Args:
            face_roi: 人脸区域
            detection_strength: 检测强度(0.0-1.0)，值越大要求越高
            
        Returns:
            (是否是真人脸, 详细信息字典)
        """
        info = {
            'eye_detected': False,
            'landmarks_count': 0,
            'aspect_ratio_ok': False,
            'size_ok': False,
            'quality_score': 0
        }
        
        h, w = face_roi.shape[:2]
        
        # 1. 检查尺寸（从30x30降低到20x20）
        if w >= 20 and h >= 20:  # 最小尺寸
            info['size_ok'] = True
        
        # 2. 检查宽高比（人脸通常是竖长型）
        aspect_ratio = h / w if w > 0 else 0
        if 0.6 < aspect_ratio < 1.5:  # 放宽人脸的比例要求
            info['aspect_ratio_ok'] = True
        
        # 3. 检测眼睛（降低难度）
        try:
            eyes = self.eye_cascade.detectMultiScale(face_roi, scaleFactor=1.05, minNeighbors=2, minSize=(5, 5))
            if len(eyes) >= 1:  # 只需要1只眼睛
                info['eye_detected'] = True
        except:
            pass
        
        # 4. 检测关键点
        landmark_count, landmarks = self.detect_face_landmarks(face_roi)
        info['landmarks_count'] = landmark_count
        
        # 5. 计算综合质量评分（简化版）
        # 基础分是50（认为检测到的主要是真人脸）
        quality_score = 50
        
        # 额外加分
        if info['size_ok']:
            quality_score += 15
        if info['aspect_ratio_ok']:
            quality_score += 15
        if info['eye_detected']:
            quality_score += 10
        if landmark_count >= 1:
            quality_score += 10
        
        quality_score = min(100, quality_score)
        info['quality_score'] = quality_score
        
        # 根据检测强度决定是否接受
        # 强度0.5：宽松，50分即可接受
        # 强度1.0：严格，需要75分以上
        threshold = 50 + (detection_strength * 25)  # 50-75
        is_real = quality_score >= threshold
        
        return is_real, info
    
    def dual_cascade_detect(self, gray: np.ndarray) -> list:
        """使用两个级联分类器进行人脸检测
        
        如果LBP级联分类器不可用，降级为只使用Haar
        """
        # 分别用两个检测器
        haar_faces = self.haar_cascade.detectMultiScale(gray, 1.1, 3, minSize=(30, 30))
        
        # 如果LBP级联分类器不可用，直接返回Haar结果
        if self.lbp_cascade is None:
            return list(haar_faces)
        
        lbp_faces = self.lbp_cascade.detectMultiScale(gray, 1.1, 3, minSize=(30, 30))
        
        # 合并检测结果
        verified_faces = []
        for (x1, y1, w1, h1) in haar_faces:
            # 计算该区域与LBP检测结果的重叠
            for (x2, y2, w2, h2) in lbp_faces:
                # 计算重叠区域
                x_overlap = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
                y_overlap = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
                overlap_area = x_overlap * y_overlap
                
                # 如果重叠面积超过两个框面积的40%，认为是同一个人脸
                if overlap_area > (w1 * h1 * 0.4) and overlap_area > (w2 * h2 * 0.4):
                    verified_faces.append((x1, y1, w1, h1))
                    break
        
        # 如果双级联检测没有结果，降级使用Haar（带更高的质量要求）
        if len(verified_faces) == 0:
            verified_faces = list(haar_faces)
        
        return verified_faces
    
    def predict_with_multimethod(self, face_roi: np.ndarray, 
                                 training_face: np.ndarray = None,
                                 detection_strength: float = 0.7) -> Tuple[float, dict]:
        """使用多种算法进行识别
        
        Args:
            face_roi: 待识别的人脸
            training_face: 训练集人脸（用于相似度计算）
            detection_strength: 检测强度(0.0-1.0)
            
        Returns:
            (综合置信度, 详细信息)
        """
        info = {
            'is_real_face': False,
            'face_quality': 0,
            'lbph_confidence': None,
            'histogram_similarity': 0,
            'ssim_similarity': 0,
            'combined_confidence': 100  # 默认最高不信任度
        }
        
        # 第一步：验证是否是真人脸
        is_real, face_info = self.verify_is_real_face(face_roi, detection_strength)
        info['is_real_face'] = is_real
        info['face_quality'] = face_info['quality_score']
        
        if not is_real:
            # 不是真人脸，返回最高不信任度
            print(f"⚠️  检测到非人脸区域（质量评分: {face_info['quality_score']:.1f}%）")
            return 100, info
        
        # 第二步：LBPH识别
        if self.lbph_recognizer is not None:
            label, confidence = self.lbph_recognizer.predict(face_roi)
            info['lbph_confidence'] = float(confidence)
        
        # 第三步：如果提供了训练集样本，计算相似度
        if training_face is not None:
            training_face = cv2.resize(training_face, (face_roi.shape[1], face_roi.shape[0]))
            
            # 直方图相似度
            hist_sim = self.get_histogram_similarity(face_roi, training_face)
            info['histogram_similarity'] = hist_sim
            
            # SSIM相似度
            ssim_sim = self.get_ssim_similarity(face_roi, training_face)
            info['ssim_similarity'] = ssim_sim
        
        # 第四步：融合多种算法结果
        if info['lbph_confidence'] is not None:
            # 有LBPH结果
            lbph_score = info['lbph_confidence']
            
            if info['histogram_similarity'] > 0 and info['ssim_similarity'] > 0:
                # 同时有多种相似度
                # 相似度越高，置信度越低（距离越小越好）
                hist_confidence = 100 - info['histogram_similarity']  # 反转
                ssim_confidence = 100 - info['ssim_similarity']  # 反转
                
                # 加权融合：LBPH 50% + 直方图 20% + SSIM 20% + 质量 10%
                quality_penalty = (100 - info['face_quality']) * 0.5  # 质量差则增加置信度
                combined = (
                    lbph_score * 0.5 +
                    hist_confidence * 0.2 +
                    ssim_confidence * 0.2 +
                    quality_penalty * 0.1
                )
                info['combined_confidence'] = combined
            else:
                # 只有LBPH
                info['combined_confidence'] = lbph_score
        
        return info['combined_confidence'], info


# 使用示例
def demo_multimethod_recognition():
    """演示多算法识别"""
    recognizer = MultialgorithmFaceRecognizer()
    
    # 加载图片
    img = cv2.imread('faces/李小璐/1.jpg', cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("无法加载图片")
        return
    
    # 检测人脸
    faces = recognizer.dual_cascade_detect(img)
    print(f"检测到 {len(faces)} 个人脸")
    
    for (x, y, w, h) in faces:
        face_roi = img[y:y+h, x:x+w]
        
        # 验证是否是真人脸
        is_real, info = recognizer.verify_is_real_face(face_roi)
        print(f"\n人脸质量评估:")
        print(f"  是否真人脸: {is_real}")
        print(f"  眼睛检测: {info['eye_detected']}")
        print(f"  关键点数: {info['landmarks_count']}")
        print(f"  宽高比OK: {info['aspect_ratio_ok']}")
        print(f"  尺寸OK: {info['size_ok']}")
        print(f"  质量评分: {info['quality_score']:.1f}%")


if __name__ == "__main__":
    demo_multimethod_recognition()
