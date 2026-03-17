# 人脸识别系统 (Face Recognition System)

这是一个基于 Python 的实时人脸识别系统。提供两种实现方式：
1. **完整版本** (`fcs.py`)：使用 face_recognition 库（需要安装 dlib）
2. **简化版本** (`lbph_system.py`)：使用 OpenCV 的 LBPH 算法（安装简单）

## 🚀 功能特点

*   **双重实现**：支持深度学习和传统机器学习两种方法
*   **实时识别**：支持通过摄像头进行实时人脸检测与比对
*   **离线训练**：能够扫描指定目录下的照片，批量提取特征并保存为本地模型
*   **双重训练方法**：支持深度学习（face_recognition）和传统机器学习（LBPH）两种训练方式
*   **动态添加**：支持在运行过程中通过图片文件添加新用户
*   **图形界面**：基于 Tkinter 开发，操作直观，适合演示与基础应用
*   **性能优化**：采用降采样和间隔帧处理技术，确保在普通电脑上也能流畅运行

## 🛠️ 安装要求

### 方式一：使用简化的 LBPH 版本（推荐，安装简单）

只需要安装基础包：
```bash
pip install opencv-contrib-python numpy pillow
```

然后运行：
```bash
python lbph_system.py
```

### 方式二：使用完整的深度学习版本

安装所有依赖：
```bash
pip install opencv-python opencv-contrib-python face_recognition numpy pillow scikit-learn
```

**注意**：
- `face_recognition` 依赖于 dlib，在 Windows 上安装可能较为复杂。如遇到安装问题，请使用方式一的 LBPH 版本。
- `scikit-learn` 用于构建近邻索引，可在大规模人脸库（例如上万甚至十万级）中显著提升识别速度。


### 3. 训练方法说明
系统提供两种不同的训练方法：

- **深度学习方法 (face_recognition)**：
  - 使用预训练的CNN模型提取128维人脸特征向量
  - 识别准确率高，但需要更多计算资源
  - 支持实时识别，性能较好

- **传统机器学习方法 (LBPH)**：
  - 使用局部二值模式直方图算法
  - 计算效率高，模型文件小
  - 适合资源受限的环境
  - 对光照和姿势变化较为敏感

## 📂 文件结构

```text
.
├── fcs.py              # 完整版本主程序 (使用face_recognition)
├── lbph_system.py      # 简化版本主程序 (只使用OpenCV LBPH)
├── test_lbph.py        # LBPH训练测试脚本
├── test_lbph_recognition.py  # LBPH识别测试脚本
├── faces/              # [数据集] 存放已知人员的照片文件夹
│   └── 姓名/           # 每个子文件夹对应一个人，内含其照片
├── trained_model/      # [模型] 存放训练好的模型文件
│   ├── face_encodings.pkl    # 深度学习模型的人脸编码
│   ├── lbph_model.yml        # LBPH模型文件
│   └── lbph_labels.pkl       # LBPH模型的标签映射
├── test_photos/        # [测试] 存放待识别的单张图片
└── README.md           # 项目说明文档
```

## 📖 使用指南

### 第一步：准备人脸数据
1.  在 `faces/` 目录下为每个人创建一个文件夹（如 `Alice`）。
2.  将该人员的照片放入文件夹中（建议 1-3 张正面清晰照）。

### 第二步：启动系统

**方式一：运行简化版本（推荐）**
```bash
python lbph_system.py
```

**方式二：运行完整版本**
```bash
python fcs.py
```

### 第三步：训练模型

**完整版本 (fcs.py)** 提供两种训练方法：
- **深度学习训练**：点击"训练模型"按钮，使用 face_recognition 库的预训练 CNN 模型
- **LBPH训练**：点击"LBPH训练"按钮，使用 OpenCV 的局部二值模式直方图算法

**简化版本 (lbph_system.py)** 只提供 LBPH 训练：
- 点击"训练LBPH模型"按钮进行训练

### 第四步：人脸识别
- **实时识别**：点击"实时识别"按钮，通过摄像头实时识别人脸
- **图片识别**：点击"识别图片"按钮，选择图片文件进行识别
- **添加人脸**：点击"添加人脸"按钮，添加新的人脸数据

### 第五步：命令行测试 (可选)
如果您想在命令行中测试训练和识别功能，可以使用提供的测试脚本：

```bash
# 测试LBPH训练
python test_lbph.py

# 测试LBPH识别
python test_lbph_recognition.py
```

## ⚠️ 注意事项

### VS Code 使用说明

**重要提醒**：请勿使用 VS Code 的 "Run Code" 按钮（右上角的播放按钮）运行 Python 文件！

**正确的使用方法**：
1. **打开终端**：在 VS Code 中按 `Ctrl + ~` 打开集成终端
2. **运行完整程序**：
   ```bash
   python lbph_system.py  # 运行简化版本（推荐）
   # 或
   python fcs.py          # 运行完整版本
   ```
3. **运行测试脚本**：
   ```bash
   python test_lbph.py
   python test_lbph_recognition.py
   ```

**为什么不能用 "Run Code" 按钮？**
- VS Code 的 Code Runner 扩展会创建临时的 `tempCodeRunnerFile.py` 文件
- 该文件只包含选中的代码片段，可能导致语法错误
- 完整的程序需要所有代码协同工作，不能分段执行

**推荐的运行方式**：
- 使用 `run.py` 启动器脚本（自动检测可用系统）：
  ```bash
  python run.py
  ```

- 如果你想用 VS Code 的 "Run Code" 按钮运行，则请打开 `run_code_runner.py` 并运行它：
  ```bash
  # 也可以在终端运行
  python run_code_runner.py
  ```

1.  **光照环境**：光线过暗或过亮都会导致识别率下降。
2.  **独占性**：一张照片中建议只包含一个人的清晰面部。
3.  **编码格式**：文件夹名称请尽量使用中文或英文，避免使用特殊字符。

---
**作者：** 饶奔 
**日期：** 2026年1月
