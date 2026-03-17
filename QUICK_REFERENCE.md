# 🎯 快速参考卡片

## 立即开始（复制粘贴）

```bash
# 方案1: 仅用增强数据 (3分钟) ⭐ 推荐初期
python train_large_scale.py --sources augmented
python lbph_system.py

# 方案2: 添加CASIA (70分钟) ⭐ 推荐中等规模
python download_casia.py           # 30分钟(后台)
python train_large_scale.py --sources augmented casia  # 40分钟
python lbph_system.py

# 方案3: 完整训练 (2.5小时)  
python download_casia.py &         # 后台下载
python download_lfw.py              # 同时下载
# 都完成后:
python train_large_scale.py --sources augmented casia lfw
python lbph_system.py
```

---

## 核心脚本

| 脚本 | 功能 | 命令 |
|------|------|------|
| data_augmentation.py | 增强数据 | `python data_augmentation.py` |
| download_casia.py | 下载CASIA | `python download_casia.py` |
| download_lfw.py | 下载LFW | `python download_lfw.py` |
| train_large_scale.py | 训练模型 | 见下方 |
| lbph_system.py | 实时识别 | `python lbph_system.py` |

---

## 训练命令参考

```bash
# 基础训练（仅增强数据）
python train_large_scale.py --sources augmented

# 多源训练
python train_large_scale.py --sources augmented casia lfw

# 快速测试（每人50张）
python train_large_scale.py --sources augmented casia --sample 50

# 自定义模型名称
python train_large_scale.py --sources augmented --model-name my_model_v1
```

## 使用自定义模型

编辑 `lbph_system.py` 第15行：
```python
model_name = "my_model_v1"  # 改这里
```

---

## 数据现状

✅ **已完成:**
- 删除穆泽麟的坏照片
- 生成251张增强图片
- 训练基础模型(3人)

📥 **可选下载:**
- CASIA数据集: 10k+人, 500MB, 30分钟
- LFW数据集: 5.7k人, 200MB, 15分钟

---

## 性能对比

| 方案 | 人数 | 耗时 | 模型大小 | 场景 |
|------|------|------|---------|------|
| 增强数据 | 3 | 3分 | 1.5MB | 演示 |
| 增强+CASIA | 1000+ | 1小时 | 50MB | **推荐** |
| 全部 | 6700+ | 2.5小时 | 80MB | 企业 |

---

## 常见问题

**Q: 下载太慢？**
```bash
# 方法1: 用代理或VPN
# 方法2: 只用增强数据
python train_large_scale.py --sources augmented

# 方法3: 手动下载后
python download_casia.py --extract-only
```

**Q: 内存不足？**
```bash
python train_large_scale.py --sources casia --sample 50
```

**Q: 预期多久完成？**
- 增强数据: 3分钟
- 增强+CASIA: 70分钟
- 全部数据: 150分钟

---

## 验证训练

```bash
# 查看标签
python -c "
import pickle
with open('trained_model/lbph_labels.pkl', 'rb') as f:
    print(pickle.load(f))
"

# 查看增强数据
ls -la faces_augmented/*/

# 检查模型文件
ls -lah trained_model/
```

---

## 目录结构

```
faces/                  原始数据 (5+5+4张)
faces_augmented/        增强数据 (251张) ✅
trained_model/          模型文件 ✅
datasets/
├── CASIA-WebFace/     可选
└── LFW/               可选
```

---

## 下一步

1. 运行 `python train_large_scale.py --sources augmented`
2. 运行 `python lbph_system.py` 测试
3. (可选) 添加CASIA/LFW扩展能力

---

**备忘单完！** 其他详情见 `README_MIXED_TRAINING.md` 和 `TRAINING_GUIDE.py`
