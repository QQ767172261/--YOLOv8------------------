使用 YOLOv8 系列模型进行目标检测任务训练 深度学习目标检测训练木材缺陷检测数据集 通过训练出的木材板材缺陷数据集的权重 推理识别干节 健全节 边界 小节 裂纹 波纹
@[toc]
以下文字及代码仅供参考学习使用。

数据集描述：

**木材缺陷检测数据集。，txt格式标注，yolo格式，已划分
训练集、验证集包含类别标签文件。
6类别：'dry_knot'干节, 'sound_knot'健全节, 'edge_knot'边界, 'small_knot'小节, 'split'裂纹, 'wave'波纹。可直接用于模型训练。**![数据集亲测可用，yolov8s所有类别平均map50为91%。](https://i-blog.csdnimg.cn/direct/2f3eee47d0e2487e9b011d868d96d977.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0be7c60c713344caa3693b762dab12b9.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ce3778416ddd45509e15372bc320273a.png)
 **木材缺陷检测数据集**使用 YOLOv8 系列模型进行目标检测任务训练。以下是一个从 **环境配置 → 数据准备 → 模型训练 → 推理部署** 的代码示例 **训练代码 + 推理代码 + 评估代码**。
以下文字及代码仅供参考学习使用。

---

## 🧰 一、环境搭建（CUDA驱动 + Anaconda + Python虚拟环境）

### 1. 安装 CUDA 驱动

确保同学你的 NVIDIA 显卡驱动已更新，并安装合适的 CUDA Toolkit（如 CUDA 11.8 或 12.1），推荐使用 [NVIDIA Driver Download](https://www.nvidia.cn/Download/index.aspx) 下载并安装。

### 2. 安装 Anaconda

从官网下载并安装 [Anaconda](https://www.anaconda.com/products/distribution#download-section)

### 3. 创建 Python 虚拟环境

```bash
conda create -n wood_yolo python=3.9
conda activate wood_yolo
```

### 4. 安装必要依赖

```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib numpy
```

> ✅ `ultralytics` 是 YOLOv8 的官方库，支持检测、分割、姿态估计等多种任务。

---

## 📁 二、数据集格式与目录结构

假设同学你已经拥有划分好的数据集：

```
wood_dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```

### 编写 `data.yaml` 文件

```yaml
train: ./images/train
val: ./images/val

nc: 6  # 六种类别
names:
  - dry_knot    # 干节
  - sound_knot  # 健全节
  - edge_knot   # 边界节
  - small_knot  # 小节
  - split       # 裂纹
  - wave        # 波纹
```

---

## 🏋️‍♂️ 三、YOLOv8 训练流程（调用官方预训练模型）

### 1. 下载官方预训练模型（YOLOv8s）

```bash
# 下载YOLOv8s预训练权重
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
```

### 2. 开始训练（命令行方式）

```bash
yolo train data=data.yaml model=yolov8s.pt epochs=100 imgsz=640 batch=16 device=0
```

参数说明：
- `data`: 数据配置文件路径
- `model`: 使用的预训练模型
- `epochs`: 训练轮数
- `imgsz`: 输入图像大小（建议640或1024）
- `batch`: 批次大小（根据显存调整）
- `device`: GPU编号（例如0）或 cpu

训练完成后，模型会保存在 `runs/detect/train/weights/best.pt`

---

## 📌 四、Python API 方式训练（可选）

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8s.pt')

# 开始训练
results = model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    name='wood_train'
)
```

---

## 🔍 五、推理与结果可视化

### 1. 单张图像推理（命令行）

```bash
yolo predict model=runs/detect/train/weights/best.pt source=path/to/test_image.jpg save=True
```

### 2. 视频或摄像头推理

```bash
# 视频
yolo predict model=runs/detect/train/weights/best.pt source=path/to/video.mp4 save=True

# 摄像头
yolo predict model=runs/detect/train/weights/best.pt source=0
```

### 3. 可视化代码（Python 示例）

```python
from ultralytics import YOLO
import cv2

model = YOLO('runs/detect/train/weights/best.pt')
image_path = 'path_to_test_image.jpg'
results = model(image_path)

for r in results:
    im_array = r.plot()  # 绘制带标签的图像
    im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
    cv2.imshow('Wood Defect Detection', im)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

---

## 📊 六、性能评估（验证集上测试 mAP）

### 1. 命令行评估

```bash
yolo val model=runs/detect/train/weights/best.pt data=data.yaml
```

输出指标包括：
- mAP50/mAP50-95：目标检测精度
- Precision / Recall：精确率与召回率![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7fe38c7dced0405bafe1a6dbf27150f6.png)


### 2. Python API 评估示例

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 在验证集上评估模型性能
metrics = model.val(data='data.yaml')

# 输出评估结果
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.precision)
print("Recall:", metrics.box.recall)
```

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a3f8301472e440dfa1f43ba517fb1daa.png)

