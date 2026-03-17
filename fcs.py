import os
import pickle
import cv2
import numpy as np

try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    face_recognition = None
    FACE_RECOGNITION_AVAILABLE = False

from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk
import threading

try:
    from sklearn.neighbors import NearestNeighbors
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class FaceRecognitionSystem:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.face_locations = []
        self.face_encodings = []
        self.face_names = []
        self.process_this_frame = True
        self.video_capture = None
        self.is_running = False

        # 用于大规模识别的近邻索引
        self.nn_model = None
        self.nn_threshold = 0.6  # 距离阈值（越小越严格，0.6为face_recognition默认值）

        self.train_dir = "faces"
        self.model_path = "trained_model/face_encodings.pkl"

        # 创建必要的文件夹
        os.makedirs(self.train_dir, exist_ok=True)
        os.makedirs("trained_model", exist_ok=True)
        os.makedirs("test_photos", exist_ok=True)

        # 加载已有模型
        self.load_trained_model()

    def load_trained_model(self):
        """加载已训练的人脸编码"""
        try:
            if os.path.exists(self.model_path):
                with open(self.model_path, 'rb') as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data['encodings']
                    self.known_face_names = data['names']
                self._build_nn_index()
                print(f"已加载 {len(self.known_face_names)} 个人的面部数据")
                return True
        except Exception as e:
            print(f"加载模型失败: {e}")
        return False

    def save_trained_model(self):
        """保存训练好的人脸编码"""
        try:
            data = {
                'encodings': self.known_face_encodings,
                'names': self.known_face_names
            }
            with open(self.model_path, 'wb') as f:
                pickle.dump(data, f)
            print("模型保存成功")
            return True
        except Exception as e:
            print(f"保存模型失败: {e}")
            return False

    def _build_nn_index(self):
        """基于已知人脸编码构建近邻索引，加速大规模识别"""
        if not SKLEARN_AVAILABLE:
            self.nn_model = None
            return

        if len(self.known_face_encodings) == 0:
            self.nn_model = None
            return

        try:
            self.nn_model = NearestNeighbors(n_neighbors=1, algorithm='auto', metric='euclidean')
            self.nn_model.fit(np.array(self.known_face_encodings))
        except Exception as e:
            print(f"构建近邻索引失败: {e}")
            self.nn_model = None

    def _get_best_match_name(self, face_encoding, tolerance=None):
        """根据给定编码查找最接近的已知人脸姓名"""
        if tolerance is None:
            tolerance = self.nn_threshold

        if self.nn_model is not None:
            distances, indices = self.nn_model.kneighbors([face_encoding], n_neighbors=1)
            if len(distances) > 0 and distances[0][0] <= tolerance:
                return self.known_face_names[indices[0][0]], distances[0][0]
            return "未知?", 1.0

        # 备选：使用 face_recognition 的线性比较（当 sklearn 未安装时）
        matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=tolerance)
        name = "未知?"
        distance = 1.0
        if len(self.known_face_encodings) > 0:
            face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = self.known_face_names[best_match_index]
                distance = face_distances[best_match_index]
        return name, distance

    def train_from_directory(self, directory=None):
        """从指定目录训练人脸数据"""
        if not FACE_RECOGNITION_AVAILABLE:
            print("face_recognition 库不可用，无法训练深度学习模型。请安装：pip install face_recognition")
            return False

        if directory is None:
            directory = self.train_dir

        self.known_face_encodings = []
        self.known_face_names = []

        print("开始训练人脸数据...")

        # 遍历目录中的每个人物文件夹
        for person_name in os.listdir(directory):
            person_dir = os.path.join(directory, person_name)
            if os.path.isdir(person_dir):
                print(f"正在处理: {person_name}")

                # 遍历该人物的所有图片
                for image_file in os.listdir(person_dir):
                    if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_path = os.path.join(person_dir, image_file)

                        # 加载图片并进行人脸编码
                        image = face_recognition.load_image_file(image_path)

                        # 检测人脸
                        face_locations = face_recognition.face_locations(image)
                        if len(face_locations) > 0:
                            # 获取第一个人脸编码
                            face_encoding = face_recognition.face_encodings(image, [face_locations[0]])[0]

                            # 添加到已知人脸列表
                            self.known_face_encodings.append(face_encoding)
                            self.known_face_names.append(person_name)
                            print(f"  已添加: {image_file}")
                        else:
                            print(f"  未检测到人脸: {image_file}")

        # 保存训练好的模型
        if len(self.known_face_names) > 0:
            self.save_trained_model()
            self._build_nn_index()
            print(f"训练完成！共训练了 {len(self.known_face_names)} 张人脸图片")
            return True
        else:
            print("训练失败：未找到有效的人脸数据")
            return False

    def train_with_lbph(self, directory=None):
        """使用LBPH算法训练人脸识别模型"""
        if directory is None:
            directory = self.train_dir

        faces = []
        labels = []
        label_dict = {}
        current_label = 0

        print("开始使用LBPH算法训练人脸数据...")

        # 遍历目录中的每个人物文件夹
        for person_name in os.listdir(directory):
            person_dir = os.path.join(directory, person_name)
            if os.path.isdir(person_dir):
                print(f"正在处理: {person_name}")
                label_dict[current_label] = person_name

                # 遍历该人物的所有图片
                for image_file in os.listdir(person_dir):
                    if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_path = os.path.join(person_dir, image_file)

                        # 加载图片并转换为灰度
                        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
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
            # 创建LBPH识别器并训练
            self.lbph_recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.lbph_recognizer.train(faces, np.array(labels))

            # 保存模型
            model_path = "trained_model/lbph_model.yml"
            self.lbph_recognizer.save(model_path)

            # 保存标签字典
            label_path = "trained_model/lbph_labels.pkl"
            with open(label_path, 'wb') as f:
                pickle.dump(label_dict, f)

            print(f"LBPH模型训练完成！共训练了 {len(faces)} 张人脸图片，来自 {len(label_dict)} 个人")
            return True
        else:
            print("训练失败：未找到有效的人脸数据")
            return False

    def recognize_faces_in_image_lbph(self, image_path):
        """使用LBPH模型识别单张图片中的人脸"""
        if not hasattr(self, 'lbph_recognizer'):
            model_path = "trained_model/lbph_model.yml"
            label_path = "trained_model/lbph_labels.pkl"
            if os.path.exists(model_path) and os.path.exists(label_path):
                self.lbph_recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.lbph_recognizer.read(model_path)
                with open(label_path, 'rb') as f:
                    self.lbph_label_dict = pickle.load(f)
            else:
                return cv2.imread(image_path), []

        # 加载图片并转换为灰度
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 检测人脸
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces_rect = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        face_names = []
        for (x, y, w, h) in faces_rect:
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))

            # 预测
            label, confidence = self.lbph_recognizer.predict(face_roi)

            if confidence < 100:  # 置信度阈值
                name = self.lbph_label_dict.get(label, "Unknown")
            else:
                name = "Unknown"

            face_names.append(name)

            # 绘制人脸框和标签
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.rectangle(image, (x, y+h-35), (x+w, y+h), (0, 255, 0), cv2.FILLED)
            cv2.putText(image, name, (x+6, y+h-6), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 1)

        return image, face_names

    def recognize_faces_in_image(self, image_path):
        """识别单张图片中的人脸"""
        if not FACE_RECOGNITION_AVAILABLE:
            raise RuntimeError("face_recognition 库不可用，无法进行识别。请安装：pip install face_recognition")

        # 加载图片
        image = face_recognition.load_image_file(image_path)

        # face_recognition.load_image_file 已经返回 RGB 格式
        rgb_image = image

        # 检测所有人脸位置
        face_locations = face_recognition.face_locations(rgb_image)

        if len(face_locations) == 0:
            return image, []

        # 获取所有人脸编码
        face_encodings = face_recognition.face_encodings(rgb_image, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            name, distance = self._get_best_match_name(face_encoding)
            face_names.append((name, distance))

        # 在图片上标注人脸
        for (top, right, bottom, left), (name, distance) in zip(face_locations, face_names):
            # 绘制人脸框
            cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)

            # 绘制姓名标签
            cv2.rectangle(image, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            display_text = f"{name}:{distance:.2f}"
            cv2.putText(image, display_text, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)

        return image, face_names

    def start_real_time_recognition(self):
        """启动实时人脸识别"""
        if not FACE_RECOGNITION_AVAILABLE:
            messagebox.showerror("错误", "face_recognition 库不可用，无法进行实时识别。请安装：pip install face_recognition")
            return

        if self.video_capture is None or not self.video_capture.isOpened():
            self.video_capture = cv2.VideoCapture(0)

        if not self.video_capture.isOpened():
            messagebox.showerror("错误", "无法打开摄像头，请检查设备连接")
            self.video_capture = None
            return

        self.is_running = True
        print("开始实时人脸识别，按'q'退出")

        while self.is_running:
            # 获取单帧画面
            ret, frame = self.video_capture.read()

            if not ret:
                break

            # 每两帧处理一次以提升性能
            if self.process_this_frame:
                # 调整帧大小以加速处理
                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

                # 转换颜色从BGR到RGB
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                # 检测人脸位置
                self.face_locations = face_recognition.face_locations(rgb_small_frame)
                self.face_encodings = face_recognition.face_encodings(rgb_small_frame, self.face_locations)

                self.face_names = []
                for face_encoding in self.face_encodings:
                    name, distance = self._get_best_match_name(face_encoding)
                    self.face_names.append((name, distance))

            self.process_this_frame = not self.process_this_frame

            # 显示结果
            for (top, right, bottom, left), (name, distance) in zip(self.face_locations, self.face_names):
                # 由于之前缩小了4倍，现在要放大回原始尺寸
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4

                # 绘制人脸框
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

                # 绘制姓名标签
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
                font = cv2.FONT_HERSHEY_DUPLEX
                display_text = f"{name}:{distance:.2f}"
                cv2.putText(frame, display_text, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)

            # 显示结果
            cv2.imshow('Face Recognition', frame)

            # 按'q'退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # 释放资源
        self.stop_real_time_recognition()

    def stop_real_time_recognition(self):
        """停止实时人脸识别"""
        self.is_running = False
        if self.video_capture:
            self.video_capture.release()
        cv2.destroyAllWindows()

    def add_new_face(self, image_path, person_name):
        """添加新的人脸数据"""
        if not FACE_RECOGNITION_AVAILABLE:
            return False, "face_recognition 库不可用，无法添加人脸数据。请安装：pip install face_recognition"

        try:
            # 加载图片并检测人脸
            image = face_recognition.load_image_file(image_path)
            face_locations = face_recognition.face_locations(image)

            if len(face_locations) == 0:
                return False, "未检测到人脸"

            # 获取人脸编码
            face_encoding = face_recognition.face_encodings(image, [face_locations[0]])[0]

            # 添加到已知人脸列表
            self.known_face_encodings.append(face_encoding)
            self.known_face_names.append(person_name)

            # 保存更新后的模型
            self.save_trained_model()
            self._build_nn_index()

            # 创建人物文件夹并保存图片
            person_dir = os.path.join(self.train_dir, person_name)
            os.makedirs(person_dir, exist_ok=True)

            # 保存图片到训练集
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(person_dir, f"{timestamp}.jpg")
            cv2.imwrite(save_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

            return True, f"成功添加 {person_name} 的人脸数据"

        except Exception as e:
            return False, f"添加人脸失败: {e}"


class FaceRecognitionGUI:
    """人脸识别系统的图形界面"""

    def __init__(self):
        self.system = FaceRecognitionSystem()
        self.root = tk.Tk()
        self.root.title("人脸识别系统")
        self.root.geometry("800x600")

        self.setup_ui()

    def setup_ui(self):
        """设置用户界面"""
        # 标题
        title_label = tk.Label(self.root, text="人脸识别系统", font=("Arial", 20, "bold"))
        title_label.pack(pady=10)

        # 状态显示
        self.status_label = tk.Label(self.root, text="准备就绪", font=("Arial", 12))
        self.status_label.pack(pady=5)

        # 按钮框架
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)

        # 训练按钮
        train_btn = tk.Button(button_frame, text="训练模型", width=15, command=self.train_model)
        train_btn.grid(row=0, column=0, padx=5, pady=5)

        # LBPH训练按钮
        train_lbph_btn = tk.Button(button_frame, text="LBPH训练", width=15, command=self.train_model_lbph)
        train_lbph_btn.grid(row=1, column=0, padx=5, pady=5)

        # 实时识别按钮
        realtime_btn = tk.Button(button_frame, text="实时识别", width=15, command=self.start_realtime)
        realtime_btn.grid(row=0, column=1, padx=5, pady=5)

        # 识别图片按钮
        recognize_btn = tk.Button(button_frame, text="识别图片", width=15, command=self.recognize_image)
        recognize_btn.grid(row=0, column=2, padx=5, pady=5)

        # LBPH识别图片按钮
        recognize_lbph_btn = tk.Button(button_frame, text="LBPH识别图片", width=15, command=self.recognize_image_lbph)
        recognize_lbph_btn.grid(row=1, column=2, padx=5, pady=5)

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
        info_label = tk.Label(self.root, text=f"已加载 {len(self.system.known_face_names)} 个人的面部数据",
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
        """训练模型"""
        self.update_status("正在训练模型...")
        success = self.system.train_from_directory()
        if success:
            self.update_status("模型训练完成")
            messagebox.showinfo("成功", f"训练完成！共训练了 {len(self.system.known_face_names)} 张人脸图片")
        else:
            self.update_status("训练失败")
            messagebox.showerror("错误", "训练失败，请检查faces文件夹中是否有正确的人脸图片")

    def train_model_lbph(self):
        """使用LBPH算法训练模型"""
        self.update_status("正在使用LBPH算法训练模型...")
        success = self.system.train_with_lbph()
        if success:
            self.update_status("LBPH模型训练完成")
            messagebox.showinfo("成功", "LBPH模型训练完成！")
        else:
            self.update_status("LBPH训练失败")
            messagebox.showerror("错误", "LBPH训练失败，请检查faces文件夹中是否有正确的人脸图片")

    def start_realtime(self):
        """启动实时识别"""
        if self.system.is_running:
            messagebox.showinfo("信息", "实时识别已在运行中")
            return

        if len(self.system.known_face_names) == 0:
            messagebox.showwarning("警告", "请先训练模型或添加人脸数据")
            return

        self.update_status("正在启动实时识别...")
        # 在新线程中启动实时识别，避免界面冻结
        thread = threading.Thread(target=self.system.start_real_time_recognition)
        thread.daemon = True
        thread.start()
        self.update_status("实时识别已启动，按'q'退出摄像头窗口")

    def recognize_image(self):
        """识别单张图片"""
        if len(self.system.known_face_names) == 0:
            messagebox.showwarning("警告", "请先训练模型或添加人脸数据")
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
            names_text = "识别到的人脸: " + ", ".join([f"{name}({distance:.2f})" for name, distance in face_names])
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, names_text)

            # 显示处理后的图片
            # result_image 已经是 RGB 格式
            result_image = cv2.resize(result_image, (400, 300))

            self.image_label.config(image=tk_image)
            self.image_label.image = tk_image

    def recognize_image_lbph(self):
        """使用LBPH模型识别单张图片"""
        # 检查LBPH模型是否存在
        model_path = "trained_model/lbph_model.yml"
        if not os.path.exists(model_path):
            messagebox.showwarning("警告", "请先使用LBPH算法训练模型")
            return

        # 选择图片文件
        file_path = filedialog.askopenfilename(
            title="选择要识别的图片",
            filetypes=[("Image files", "*.jpg *.jpeg *.png")]
        )

        if not file_path:
            return

        self.update_status("正在使用LBPH模型识别图片...")

        # 识别人脸
        result_image, face_names = self.system.recognize_faces_in_image_lbph(file_path)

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
    print("人脸识别系统")
    print("=" * 50)
    print("\n功能说明:")
    print("1. 将人脸图片按人名放在faces文件夹中（每人一个文件夹）")
    print("2. 点击'训练模型'按钮使用深度学习方法训练人脸数据")
    print("3. 点击'LBPH训练'按钮使用传统机器学习方法训练人脸数据")
    print("4. 使用'实时识别'进行摄像头实时识别（使用深度学习模型）")
    print("5. 使用'识别图片'使用深度学习模型识别单张图片中的人脸")
    print("6. 使用'LBPH识别图片'使用LBPH模型识别单张图片中的人脸")
    print("7. 使用'添加人脸'添加新的人脸数据（添加到深度学习模型）")
    print("\n按Ctrl+C退出程序")

    # 启动GUI
    gui = FaceRecognitionGUI()
    gui.run()


if __name__ == "__main__":
    main()