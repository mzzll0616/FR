#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的LBPH人脸识别系统
只使用OpenCV，不依赖face_recognition库
"""

import os
import pickle
import cv2
import numpy as np
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk, ImageDraw, ImageFont
import threading


class LBPHFaceRecognitionSystem:
    """基于LBPH的人脸识别系统"""

    def __init__(self):
        self.recognizer = None
        self.label_dict = {}
        self.train_dir = "faces"
        self.model_path = "trained_model/lbph_model.yml"
        self.labels_path = "trained_model/lbph_labels.pkl"
        
        # 置信度阈值：confidence值小于此值则认可识别，否则判定为未知/陌生人
        # LBPH数值越小越好（0最好），建议30-50为最佳范围
        self.confidence_threshold = 110

        # 创建必要的文件夹
        os.makedirs(self.train_dir, exist_ok=True)
        os.makedirs("trained_model", exist_ok=True)
        os.makedirs("test_photos", exist_ok=True)

        # 加载已有模型
        self.load_trained_model()

    def load_trained_model(self):
        """加载已训练的LBPH模型"""
        try:
            if os.path.exists(self.model_path) and os.path.exists(self.labels_path):
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.read(self.model_path)
                with open(self.labels_path, 'rb') as f:
                    self.label_dict = pickle.load(f)
                print(f"已加载 LBPH 模型，包含 {len(self.label_dict)} 个人的数据")
                return True
        except Exception as e:
            print(f"加载模型失败: {e}")
        return False

    def draw_text_on_frame(self, frame, text, position, color, font_size=20):
        """在OpenCV帧上绘制中文文本"""
        # 将OpenCV图像转换为PIL图像
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(frame_pil)
        
        # 尝试加载中文字体，如果失败则使用默认字体
        try:
            # 使用系统默认中文字体
            font = ImageFont.truetype("simsun.ttc", font_size)
        except:
            try:
                font = ImageFont.truetype("msyh.ttc", font_size)
            except:
                # 如果中文字体不可用，使用默认字体
                font = ImageFont.load_default()
        
        # 绘制文本
        draw.text(position, text, fill=color, font=font)
        
        # 转换回OpenCV格式
        frame_cv = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
        return frame_cv

    def train_from_directory(self, directory=None):
        if directory is None:
            directory = self.train_dir

        faces = []
        labels = []
        self.label_dict = {}
        current_label = 0

        print("开始使用LBPH算法训练人脸数据...")

        # 遍历目录中的每个人物文件夹
        for person_name in os.listdir(directory):
            person_dir = os.path.join(directory, person_name)
            if os.path.isdir(person_dir):
                print(f"正在处理: {person_name}")
                self.label_dict[current_label] = person_name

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
                        faces_rect = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))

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
            # 创建LBPH识别器并训练
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.train(faces, np.array(labels))

            # 保存模型
            self.recognizer.save(self.model_path)

            # 保存标签字典
            with open(self.labels_path, 'wb') as f:
                pickle.dump(self.label_dict, f)

            print(f"LBPH模型训练完成！共训练了 {len(faces)} 张人脸图片，来自 {len(self.label_dict)} 个人")
            return True
        else:
            print("训练失败：未找到有效的人脸数据")
            return False

    def recognize_faces_in_image(self, image_path):
        """识别单张图片中的人脸"""
        if self.recognizer is None:
            return cv2.imread(image_path), []

        # 加载图片并转换为灰度
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 检测人脸
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces_rect = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))

        face_names = []
        for (x, y, w, h) in faces_rect:
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))

            # 预测
            label, confidence = self.recognizer.predict(face_roi)
            
            # 将label转换为Python int类型
            label = int(label)
            confidence = float(confidence)

            # 根据置信度判断是否接受识别
            if confidence <= self.confidence_threshold:
                # 置信度优秀，接受识别
                name = self.label_dict.get(label, "未知")
            else:
                # 置信度不够或是陌生人
                name = "陌生人"

            face_names.append(name)

            # 根据置信度选择颜色
            if confidence <= self.confidence_threshold:
                color = (0, 255, 0)  # 绿色 - 成功识别
            else:
                color = (0, 0, 255)  # 红色 - 陌生人或低置信

            # 绘制人脸框和标签
            cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(image, (x, y+h-35), (x+w, y+h), color, cv2.FILLED)
            display_text = f"{name}:{confidence:.0f}"
            # 使用PIL绘制中文文本
            image = self.draw_text_on_frame(image, display_text, (x+6, y+h-20), (255, 255, 255), font_size=20)

        return image, face_names

    def start_real_time_recognition(self):
        """启动实时人脸识别"""
        if self.recognizer is None:
            messagebox.showerror("错误", "请先训练LBPH模型")
            return

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头")
            return

        print("开始LBPH实时人脸识别，按'q'退出")
        print(f"当前模型包含的人员: {self.label_dict}")
        print(f"识别器状态: {self.recognizer is not None}")
        print("-" * 60)

        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        frame_count = 0
        recognized_count = 0
        no_face_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # 重要：降低检测难度，确保能检测到人脸
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))

            # 主要调试：检测人脸状态
            if len(faces) == 0:
                no_face_frames += 1
                if no_face_frames % 30 == 0:
                    print(f"[第{frame_count}帧] ⚠️ 未检测到人脸 (连续{no_face_frames}帧)")
            else:
                no_face_frames = 0

            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (100, 100))

                # 预测
                label, confidence = self.recognizer.predict(face_roi)
                
                # 将label转换为Python int类型
                label = int(label)
                confidence = float(confidence)

                # 详细调试输出
                print(f"[第{frame_count}帧] label={label}, confidence={confidence:.2f}, threshold={self.confidence_threshold}")

                # 根据置信度判断是否接受识别
                if confidence <= self.confidence_threshold:
                    # 置信度优秀，接受识别
                    name = self.label_dict.get(label, "未知")
                    color = (0, 255, 0)  # 绿色 - 高置信，成功识别
                else:
                    # 置信度不够或是陌生人
                    name = "陌生人"
                    color = (0, 0, 255)  # 红色 - 低置信或陌生人
                
                recognized_count += 1

                # 显示姓名、置信度和质量
                display_text = f"{name}:{confidence:.0f}"

                # 绘制人脸框
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.rectangle(frame, (x, y+h-35), (x+w, y+h), color, cv2.FILLED)
                
                # 使用PIL绘制中文文本
                frame = self.draw_text_on_frame(frame, display_text, (x+6, y+h-20), (255, 255, 255), font_size=20)

            # 在视频上显示统计信息
            stats_text = f"Frame: {frame_count} | Faces: {len(faces)} | Recognized: {recognized_count}"
            cv2.putText(frame, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow('LBPH Face Recognition', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        print("-" * 60)
        print(f"结束识别。总帧数: {frame_count}, 检测到人脸的帧: {frame_count - no_face_frames}")

    def add_new_face(self, image_path, person_name):
        """添加新的人脸数据"""
        try:
            # 加载图片并检测人脸
            image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces_rect = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))

            if len(faces_rect) == 0:
                return False, "未检测到人脸"

            # 使用第一个人脸
            (x, y, w, h) = faces_rect[0]
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))

            # 如果模型不存在，创建新模型
            if self.recognizer is None:
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.label_dict = {}
                current_label = 0
            else:
                # 找到新的标签号
                current_label = max(self.label_dict.keys()) + 1 if self.label_dict else 0

            self.label_dict[current_label] = person_name

            # 重新训练模型（这里简化处理，实际应该增量训练）
            # 为了简单，我们重新训练所有数据
            self.train_from_directory()

            # 创建人物文件夹并保存图片
            person_dir = os.path.join(self.train_dir, person_name)
            os.makedirs(person_dir, exist_ok=True)

            # 保存图片到训练集
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(person_dir, f"{timestamp}.jpg")
            cv2.imwrite(save_path, image)

            return True, f"成功添加 {person_name} 的人脸数据"

        except Exception as e:
            return False, f"添加人脸失败: {e}"


class LBPHFaceRecognitionGUI:
    """LBPH人脸识别系统的图形界面"""

    def __init__(self):
        self.system = LBPHFaceRecognitionSystem()
        self.root = tk.Tk()
        self.root.title("LBPH人脸识别系统")
        self.root.geometry("800x600")

        self.setup_ui()

    def setup_ui(self):
        """设置用户界面"""
        # 标题
        title_label = tk.Label(self.root, text="LBPH人脸识别系统", font=("Arial", 20, "bold"))
        title_label.pack(pady=10)

        # 状态显示
        self.status_label = tk.Label(self.root, text="准备就绪", font=("Arial", 12))
        self.status_label.pack(pady=5)

        # 按钮框架
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)

        # 训练按钮
        train_btn = tk.Button(button_frame, text="训练LBPH模型", width=15, command=self.train_model)
        train_btn.grid(row=0, column=0, padx=5, pady=5)

        # 实时识别按钮
        realtime_btn = tk.Button(button_frame, text="实时识别", width=15, command=self.start_realtime)
        realtime_btn.grid(row=0, column=1, padx=5, pady=5)

        # 识别图片按钮
        recognize_btn = tk.Button(button_frame, text="识别图片", width=15, command=self.recognize_image)
        recognize_btn.grid(row=0, column=2, padx=5, pady=5)

        # 添加人脸按钮
        add_face_btn = tk.Button(button_frame, text="添加人脸", width=15, command=self.add_face)
        add_face_btn.grid(row=0, column=3, padx=5, pady=5)

        # 结果显示区域
        result_frame = tk.LabelFrame(self.root, text="识别结果", padx=10, pady=10)
        result_frame.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)

        # 图片显示
        self.image_label = tk.Label(result_frame)
        self.image_label.pack(pady=10)

        # 结果显示文本
        self.result_text = tk.Text(result_frame, height=5, width=60)
        self.result_text.pack(pady=10)

        # 底部信息
        info_label = tk.Label(self.root, text=f"已加载 {len(self.system.label_dict)} 个人的LBPH数据",
                              font=("Arial", 10))
        info_label.pack(pady=5)

        # 退出按钮
        exit_btn = tk.Button(self.root, text="退出系统", width=15, command=self.root.quit)
        exit_btn.pack(pady=10)

    def update_status(self, message):
        """更新状态信息"""
        self.status_label.config(text=message)
        self.root.update()

    def train_model(self):
        """训练LBPH模型"""
        self.update_status("正在训练LBPH模型...")
        success = self.system.train_from_directory()
        if success:
            self.update_status("LBPH模型训练完成")
            messagebox.showinfo("成功", "LBPH模型训练完成！")
        else:
            self.update_status("训练失败")
            messagebox.showerror("错误", "训练失败，请检查faces文件夹中是否有正确的人脸图片")

    def start_realtime(self):
        """启动实时识别"""
        if self.system.recognizer is None:
            messagebox.showwarning("警告", "请先训练LBPH模型")
            return

        self.update_status("正在启动实时识别...")
        # 在新线程中启动实时识别，避免界面冻结
        thread = threading.Thread(target=self.system.start_real_time_recognition)
        thread.daemon = True
        thread.start()
        self.update_status("实时识别已启动，按'q'退出摄像头窗口")

    def recognize_image(self):
        """识别单张图片"""
        if self.system.recognizer is None:
            messagebox.showwarning("警告", "请先训练LBPH模型")
            return

        # 选择图片文件
        file_path = filedialog.askopenfilename(
            title="选择要识别的图片",
            filetypes=[("Image files", "*.jpg *.jpeg *.png")]
        )

        if not file_path:
            return

        self.update_status("正在识别图片...")

        # 识别人脸
        result_image, face_names = self.system.recognize_faces_in_image(file_path)

        # 显示结果
        if len(face_names) == 0:
            self.update_status("未检测到人脸")
            messagebox.showinfo("结果", "未检测到人脸")
        else:
            self.update_status(f"识别到 {len(face_names)} 张人脸")

            # 显示识别到的姓名
            names_text = "识别到的人脸: " + ", ".join(face_names)
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, names_text)

            # 显示处理后的图片
            result_image = cv2.resize(result_image, (400, 300))
            # 转换为PIL格式
            pil_image = Image.fromarray(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
            tk_image = ImageTk.PhotoImage(pil_image)

            self.image_label.config(image=tk_image)
            self.image_label.image = tk_image

    def add_face(self):
        """添加新的人脸"""
        # 选择图片文件
        file_path = filedialog.askopenfilename(
            title="选择人脸图片",
            filetypes=[("Image files", "*.jpg *.jpeg *.png")]
        )

        if not file_path:
            return

        # 输入姓名
        person_name = tk.simpledialog.askstring("输入姓名", "请输入此人的姓名:")
        if not person_name:
            return

        self.update_status(f"正在添加 {person_name} 的人脸数据...")

        # 添加人脸
        success, message = self.system.add_new_face(file_path, person_name)

        if success:
            self.update_status(message)
            messagebox.showinfo("成功", message)
        else:
            self.update_status("添加失败")
            messagebox.showerror("错误", message)

    def run(self):
        """运行GUI"""
        self.root.mainloop()


def main():
    """主函数"""
    print("=" * 50)
    print("LBPH人脸识别系统")
    print("=" * 50)
    print("\n功能说明:")
    print("1. 将人脸图片按人名放在faces文件夹中（每人一个文件夹）")
    print("2. 点击'训练LBPH模型'按钮训练人脸数据")
    print("3. 使用'实时识别'进行摄像头实时识别")
    print("4. 使用'识别图片'识别单张图片中的人脸")
    print("5. 使用'添加人脸'添加新的人脸数据")
    print("\n这是一个简化的LBPH人脸识别系统，不依赖face_recognition库")
    print("\n按Ctrl+C退出程序")

    # 启动GUI
    gui = LBPHFaceRecognitionGUI()
    gui.run()


if __name__ == "__main__":
    main()