import os
import random
import importlib.util

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
import torch.onnx

# 1. 配置
DATA_DIR = './dataset'
MODEL_SAVE_PATH = 'custom_model.onnx'
NUM_EPOCHS = 8
BATCH_SIZE = 32
input_size = 224
VAL_SPLIT = 0.2
SEED = 42
LR = 3e-4
WEIGHT_DECAY = 1e-4
EXPORT_ONNX = True

# 2. 数据预处理 (必须记住这个 mean 和 std，Java 端要用一样的)
normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(input_size, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    normalize,
])

val_transforms = transforms.Compose([
    transforms.Resize(int(input_size * 1.14)),
    transforms.CenterCrop(input_size),
    transforms.ToTensor(),
    normalize,
])

# 固定随机种子，保证可复现
random.seed(SEED)
torch.manual_seed(SEED)

train_dataset_full = datasets.ImageFolder(DATA_DIR, transform=train_transforms)
val_dataset_full = datasets.ImageFolder(DATA_DIR, transform=val_transforms)
class_names = train_dataset_full.classes
print(f"检测到的类别(按文件夹字典序): {class_names}")
print(f"类别索引映射: {dict((name, i) for i, name in enumerate(class_names))}")

num_samples = len(train_dataset_full)
num_val = max(1, int(num_samples * VAL_SPLIT))
g = torch.Generator().manual_seed(SEED)
indices = torch.randperm(num_samples, generator=g).tolist()
val_indices = indices[:num_val]
train_indices = indices[num_val:]

train_dataset = torch.utils.data.Subset(train_dataset_full, train_indices)
val_dataset = torch.utils.data.Subset(val_dataset_full, val_indices)

print(f"样本总数: {num_samples}, 训练: {len(train_dataset)}, 验证: {len(val_dataset)}")

num_workers = 0 if os.name == 'nt' else 4
pin_memory = torch.cuda.is_available()

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=pin_memory,
)
val_loader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=pin_memory,
)

# 3. 加载预训练模型 (MobileNet V3 Small)
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

# 4. 修改最后一层分类器 (适应你的二分类需求：是目标 vs 不是目标)
# MobileNetV3 的分类器结构可能不同，需根据 print(model) 调整，通常是 model.classifier[3]
num_ftrs = model.classifier[3].in_features
model.classifier[3] = nn.Linear(num_ftrs, 2) # 输出 2 类

# 5. 训练模型 (简单版)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 类别不均衡：按训练集统计权重，给 CrossEntropyLoss
train_targets = torch.tensor([train_dataset_full.targets[i] for i in train_indices], dtype=torch.long)
class_counts = torch.bincount(train_targets, minlength=len(class_names)).float()
print(f"训练集类别计数: {dict((class_names[i], int(class_counts[i].item())) for i in range(len(class_names)))}")

eps = 1e-6
class_weights = (class_counts.sum() / (len(class_names) * (class_counts + eps))).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

use_amp = torch.cuda.is_available()
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

print("开始训练...")
best_val_acc = 0.0
best_state_dict = None
for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / max(1, len(train_loader))
    train_acc = 100 * correct / max(1, total)

    # 验证
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss = val_loss / max(1, len(val_loader))
    val_acc = 100 * val_correct / max(1, val_total)

    scheduler.step()

    if val_acc >= best_val_acc:
        best_val_acc = val_acc
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(
        f"Epoch {epoch+1}/{NUM_EPOCHS}, "
        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
    )

# 6. 导出为 ONNX (关键步骤)
print("正在导出 ONNX...")
if EXPORT_ONNX:
    missing = []
    if importlib.util.find_spec("onnx") is None:
        missing.append("onnx")
    if importlib.util.find_spec("onnxscript") is None:
        missing.append("onnxscript")

    if missing:
        print(
            "ONNX 导出依赖缺失: "
            + ", ".join(missing)
            + "\n请先安装: pip install onnx onnxscript\n(或 conda install -c conda-forge onnx onnxscript)\n"
            "已跳过 ONNX 导出。"
        )
        raise SystemExit(0)
model.eval()
if best_state_dict is not None:
    model.load_state_dict(best_state_dict)

# ONNX 导出建议在 CPU 上进行，避免把 CUDA 算子/设备信息带进去
model_cpu = model.to('cpu')
dummy_input = torch.randn(1, 3, input_size, input_size)
torch.onnx.export(
    model_cpu,
    dummy_input,
    MODEL_SAVE_PATH,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
    # PyTorch 新导出器会自动使用较新 opset；这里直接用 18，避免 18 -> 12 的转换失败告警
    opset_version=18,
    do_constant_folding=True,
    # legacy 导出器对 dynamic_axes 更友好；若你未来要迁移 dynamo 导出，再考虑 dynamic_shapes
    dynamo=False,
)
print(f"模型已保存为 {MODEL_SAVE_PATH}")