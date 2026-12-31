import argparse
import os
from pathlib import Path

import numpy as np


def _build_val_transforms(input_size: int):
    from torchvision import transforms

    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return transforms.Compose(
        [
            transforms.Resize(int(input_size * 1.14)),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            normalize,
        ]
    )


def _load_class_names(data_dir: str) -> list[str]:
    # torchvision.datasets.ImageFolder uses sorted subdir names
    p = Path(data_dir)
    return sorted([d.name for d in p.iterdir() if d.is_dir()])


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def _classification_report(cm: np.ndarray) -> str:
    # Per-class precision/recall/f1 from confusion matrix
    num_classes = cm.shape[0]
    lines = []
    lines.append("class\tprecision\trecall\tf1\tsupport")
    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        lines.append(f"{i}\t{precision:.4f}\t{recall:.4f}\t{f1:.4f}\t{support}")

    acc = cm.trace() / max(1, cm.sum())
    lines.append(f"accuracy\t\t\t{acc:.4f}\t{cm.sum()}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate an ONNX classifier on the same val split as train.py")
    parser.add_argument("--data", default="./dataset", help="Dataset root (ImageFolder style)")
    parser.add_argument("--model", default="custom_model.onnx", help="Path to ONNX model")
    parser.add_argument("--input-size", type=int, default=224)
    # 有些通过样例 batch=1 导出的 ONNX 可能内部 reshape 固定了 batch=1，无法直接跑 batch>1。
    # 为了稳妥起见，默认用 batch=1；若用户指定更大 batch，会在失败时自动降级为逐张推理。
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import onnxruntime as ort
    except Exception as e:
        raise SystemExit(
            "缺少依赖 onnxruntime。请先安装: pip install onnxruntime\n"
            "(若你有 NVIDIA GPU 也可用: pip install onnxruntime-gpu)\n"
            f"原始错误: {e}"
        )

    from torchvision import datasets
    import torch

    data_dir = args.data
    model_path = args.model
    if not Path(model_path).exists():
        raise SystemExit(f"模型文件不存在: {Path(model_path).resolve()}")

    transforms = _build_val_transforms(args.input_size)
    dataset = datasets.ImageFolder(data_dir, transform=transforms)
    class_names = dataset.classes

    num_samples = len(dataset)
    num_val = max(1, int(num_samples * args.val_split))
    g = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(num_samples, generator=g).tolist()
    val_indices = indices[:num_val]

    val_dataset = torch.utils.data.Subset(dataset, val_indices)

    num_workers = 0 if os.name == "nt" else 4
    loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    y_true_all: list[int] = []
    y_pred_all: list[int] = []

    for images, labels in loader:
        x = images.detach().cpu().numpy().astype(np.float32)
        labels_np = labels.detach().cpu().numpy().astype(np.int64)

        try:
            logits = sess.run([output_name], {input_name: x})[0]
            pred = np.argmax(logits, axis=1).astype(np.int64)
            y_true_all.extend(labels_np.tolist())
            y_pred_all.extend(pred.tolist())
        except Exception as e:
            # 常见原因：模型导出时内部 reshape 固定了 batch=1
            # 这里降级为逐样本推理，保证验证可用。
            for i in range(x.shape[0]):
                logits_1 = sess.run([output_name], {input_name: x[i : i + 1]})[0][0]
                pred_1 = int(np.argmax(logits_1))
                y_true_all.append(int(labels_np[i]))
                y_pred_all.append(pred_1)

    y_true = np.asarray(y_true_all, dtype=np.int64)
    y_pred = np.asarray(y_pred_all, dtype=np.int64)

    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    cm = _confusion_matrix(y_true, y_pred, num_classes=len(class_names))

    print(f"classes: {class_names}")
    print(f"val samples: {len(val_dataset)}/{num_samples} (val_split={args.val_split}, seed={args.seed})")
    print(f"accuracy: {acc * 100:.2f}%")
    print("confusion_matrix (rows=true, cols=pred):")
    print(cm)
    print(_classification_report(cm))

    # If there's a 'target' folder, print its class metrics explicitly
    if "target" in class_names:
        idx = class_names.index("target")
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        print(f"target precision={precision:.4f}, recall={recall:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
