"""
混合训练系统完整使用指南
====================================

目录结构：
  faces/                          # 原始训练数据
    ├── 穆泽麟/                   # 关键：删除那张坏照片！
    ├── 李小璐/
    └── 范冰冰/

  faces_augmented/                # 增强后的数据 (自动生成)
    ├── 穆泽麟/
    ├── 李小璐/
    └── 范冰冰/

  datasets/                       # 大规模集群数据
    ├── CASIA-WebFace/original
    │   └── organized/           # 1000人，~50万张
    └── LFW/original
        └── organized/           # 5749人，~13k张

  trained_model/                  # 训练后的模型
    ├── lbph_model_large.yml      # 大规模模型
    ├── lbph_model_large_labels.pkl
    ├── lbph_model_augmented.yml  # 仅增强数据模型
    └── ...

====================================
【第一步】清理并增强原始数据
====================================

1. 首先删除穆泽麟的那张坏照片：
   删除: faces/穆泽麟/6ae5e966bec828ce3e31ab7ef34901d5.jpg

2. 运行数据增强脚本：
   python data_augmentation.py

   输出示例：
   ✓ 穆泽麟：5张原始 + 80张增强 = 85张
   ✓ 李小璐：5张原始 + 80张增强 = 85张
   ✓ 范冰冰：4张原始 + 80张增强 = 84张
   ---
   总计：~240张高质量训练数据

====================================
【第二步】下载公开数据集（可选）
====================================

选项A：仅用增强数据（快速）
  适合：快速测试，日常使用
  耗时：~2分钟
  跳过下面的步骤，直接去第三步

选项B：添加CASIA数据集（推荐）
  适合：需要泛化能力强的模型
  耗时：下载30分钟 + 解压10分钟 + 训练30分钟 = ~70分钟

  运行：
  python download_casia.py

  如果下载失败，可以手动从以下地址下载：
    官方: https://github.com/caoyuting96/CASIA-WebFace/releases
    备用: https://www.dropbox.com/s/jmpaz1b4f4dv1fg/CASIA-WebFace.zip

  然后放到: 项目目录/datasets/CASIA-WebFace/
  运行: python download_casia.py --extract-only

选项C：添加LFW数据集（可选）
  适合：需要高难度、自然场景识别
  耗时：下载15分钟 + 解压5分钟

  运行：
  python download_lfw.py

  如果下载失败，手动下载：
    官方: http://vis-www.cs.umass.edu/lfw/
    GitHub: https://github.com/cmusatyalab/openface

选项D：全部下载（完整）
  如果网络好，可以同时运行：
  python download_casia.py &  # 后台运行CASIA
  python download_lfw.py      # 前台运行LFW

====================================
【第三步】训练模型
====================================

使用场景对应命令：

1️⃣  仅用增强数据（最快，推荐初期）
   python train_large_scale.py --sources augmented
   耗时：2-5分钟
   模型大小：~1MB
   识别人数：3人

2️⃣  增强数据 + CASIA（推荐组合）
   python train_large_scale.py --sources augmented casia
   耗时：45-60分钟
   模型大小：~50MB
   识别人数：1000+人，200万+图片特征

3️⃣  所有数据（完整训练）
   python train_large_scale.py --sources augmented casia lfw
   耗时：60-90分钟
   模型大小：~80MB
   识别人数：6700+人，250万+图片特征
   效果：★★★★★ (最强泛化能力)

4️⃣  快速测试（每人仅用50张）
   python train_large_scale.py --sources augmented casia --sample 50
   耗时：15-20分钟
   这个用来快速测试效果，不影响完整训练

5️⃣  仅CASIA数据（替代方案）
   python train_large_scale.py --sources casia
   耗时：40分钟

====================================
【第四步】验证并使用模型
====================================

1. 查看训练结果：
   ls -la trained_model/

   应该看到：
   ✓ lbph_model_large.yml         (~50MB)
   ✓ lbph_model_large_labels.pkl  (~几KB)

2. 列出识别的人物：
   python -c "
   import pickle
   with open('trained_model/lbph_model_large_labels.pkl', 'rb') as f:
       labels = pickle.load(f)
   print(f'总人数: {len(labels)}')
   print('前20人:')
   for name, id in sorted(labels.items(), key=lambda x: x[1])[:20]:
       print(f'  {id}: {name}')
   "

3. 实时识别测试（使用新模型）：
   修改 lbph_system.py 的第一行：
   OLD: model_name = "lbph_model"
   NEW: model_name = "lbph_model_large"

   然后运行：
   python lbph_system.py

4. 测试识别精度：
   python test_lbph_recognition.py

====================================
【第五步】性能优化（可选）
====================================

如果识别太慢，可以在 lbph_system.py 中调整：

  # 方案A：减少图片处理大小
  face_roi = cv2.resize(face_roi, (100, 100))  # 改成(80, 80)

  # 方案B：降低检测敏感性
  minSize=(50, 50)  # 从(30, 30)改大

  # 方案C：每次识别只用前N个请况
  if confidence <= self.confidence_threshold:
      ...  # 添加提前exit逻辑

====================================
【故障排除】
====================================

问题1：内存不足
  解决：使用 --sample 限制每人图片数
  python train_large_scale.py --sources augmented casia --sample 100

问题2：下载太慢
  解决：
  - 使用代理或VPN
  - 手动下载后用 --extract-only 解压
  - 只用增强数据，跳过公开集

问题3：训练中断
  解决：
  - 关闭其他占用内存的程序
  - 用 --sample 50 降低数据量
  - 使用 --sources augmented 只训练小数据

问题4：模型识别准确率低
  解决：
  - 增加训练数据（添加更多自己的照片）
  - 调整置信度阈值 (lbph_system.py 第15行)
  - 确保训练数据质量高（避免侧脸、模糊）

====================================
【进阶：自定义训练】
====================================

添加你自己的数据集：
  1. 在 datasets/ 创建新目录，如 datasets/MyPeople/
  2. 按人名分类：datasets/MyPeople/张三/, datasets/MyPeople/李四/
  3. 修改 train_large_scale.py 中的 data_sources 字典
  4. 运行：python train_large_scale.py --sources MyPeople

====================================
【时间估计】
====================================

总耗时参考：

仅增强数据:
  ✓ 增强: 3分钟
  ✓ 训练: 3分钟
  ✓ 测试: 1分钟
  ---
  总计: ~7分钟

推荐组合（增强 + CASIA）:
  ✓ 增强: 3分钟
  ✓ CASIA下载: 30分钟 (取决于网络)
  ✓ CASIA解压: 10分钟
  ✓ 训练: 50分钟
  ---
  总计: ~93分钟（1.5小时）

完整（所有数据）:
  ✓ 增强: 3分钟
  ✓ CASIA: 40分钟 (下载+解压+整理)
  ✓ LFW: 20分钟 (下载+解压)
  ✓ 训练: 80分钟
  ---
  总计: ~143分钟（2.5小时）

====================================
【建议流程】
====================================

🚀 快速开始（推荐）:
  1. python data_augmentation.py
     (3分钟)
  2. python train_large_scale.py --sources augmented
     (3分钟)
  3. python lbph_system.py
     (开始使用!)

🎯 中规模部署（推荐用于生产）:
  1. python data_augmentation.py
  2. python download_casia.py
     (背景运行，大约40分钟)
  3等下载完后: python train_large_scale.py --sources augmented casia
  4. python lbph_system.py

🔬 学术研究（完整）:
  按第二步和第三步的完整指南进行
  使用所有三个数据源

====================================
【成功标志】
====================================

✓ 模型大小在 1MB-100MB 之间
✓ labels.pkl 能成功加载
✓ lbph_system.py 能启动摄像头
✓ 训练集的人物能被正确识别（绿框）
✓ 陌生人被标记为"陌生人"（红框）

====================================
有任何问题，可以查看各个脚本的内部注释！
"""

if __name__ == "__main__":
    print(__doc__)
