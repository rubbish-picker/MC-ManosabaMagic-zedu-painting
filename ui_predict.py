import argparse
import os
from pathlib import Path

import numpy as np


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-12)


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
    p = Path(data_dir)
    if not p.exists():
        return []
    return sorted([d.name for d in p.iterdir() if d.is_dir()])


def main() -> int:
    parser = argparse.ArgumentParser(description="Simple local UI for ONNX image classification")
    parser.add_argument("--data", default="./dataset", help="Dataset root (for class names order)")
    parser.add_argument("--model", default="custom_model.onnx", help="Path to ONNX model")
    parser.add_argument("--input-size", type=int, default=224)
    args = parser.parse_args()

    try:
        import onnxruntime as ort
    except Exception as e:
        raise SystemExit(
            "缺少依赖 onnxruntime。请先安装: pip install onnxruntime\n"
            "(若你有 NVIDIA GPU 也可用: pip install onnxruntime-gpu)\n"
            f"原始错误: {e}"
        )

    try:
        from PIL import Image, ImageTk
    except Exception as e:
        raise SystemExit(f"缺少依赖 Pillow。请先安装: pip install pillow\n原始错误: {e}")

    import tkinter as tk
    from tkinter import filedialog, ttk

    import torch

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"模型文件不存在: {model_path.resolve()}")

    class_names = _load_class_names(args.data)
    if not class_names:
        class_names = ["class0", "class1"]

    transforms = _build_val_transforms(args.input_size)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    root = tk.Tk()
    root.title("ONNX 图片分类预览")
    root.geometry("720x520")

    frm = ttk.Frame(root, padding=10)
    frm.pack(fill=tk.BOTH, expand=True)

    top = ttk.Frame(frm)
    top.pack(fill=tk.X)

    status_var = tk.StringVar(value="请选择一张图片进行预测")
    status = ttk.Label(frm, textvariable=status_var)
    status.pack(anchor=tk.W, pady=(8, 8))

    img_label = ttk.Label(frm)
    img_label.pack(anchor=tk.CENTER, pady=(8, 8))

    pred_text = tk.Text(frm, height=10, width=80)
    pred_text.pack(fill=tk.BOTH, expand=True)

    img_tk_holder = {"img": None}  # keep reference

    def run_predict(image_path: str) -> None:
        im = Image.open(image_path).convert("RGB")

        # preview (fit within 360x360)
        preview = im.copy()
        preview.thumbnail((360, 360))
        img_tk_holder["img"] = ImageTk.PhotoImage(preview)
        img_label.configure(image=img_tk_holder["img"])

        x = transforms(im)  # torch tensor [3,H,W]
        x = x.unsqueeze(0)  # [1,3,H,W]
        x_np = x.detach().cpu().numpy().astype(np.float32)

        logits = sess.run([output_name], {input_name: x_np})[0][0]
        probs = _softmax(np.asarray(logits, dtype=np.float32))

        order = np.argsort(-probs)
        pred_text.delete("1.0", tk.END)
        pred_text.insert(tk.END, f"image: {image_path}\n")
        pred_text.insert(tk.END, f"pred: {class_names[int(order[0])] if int(order[0]) < len(class_names) else int(order[0])}\n\n")
        pred_text.insert(tk.END, "probs:\n")
        for idx in order[: min(10, len(probs))]:
            name = class_names[int(idx)] if int(idx) < len(class_names) else str(int(idx))
            pred_text.insert(tk.END, f"  {name}: {probs[int(idx)] * 100:.2f}%\n")

    def on_open() -> None:
        initial = os.getcwd()
        file_path = filedialog.askopenfilename(
            initialdir=initial,
            title="选择图片",
            filetypes=[
                ("Images", "*.png;*.jpg;*.jpeg;*.webp;*.bmp"),
                ("All files", "*.*"),
            ],
        )
        if not file_path:
            return
        status_var.set("正在预测...")
        root.update_idletasks()
        try:
            run_predict(file_path)
            status_var.set("完成")
        except Exception as e:
            status_var.set(f"预测失败: {e}")

    btn = ttk.Button(top, text="选择图片...", command=on_open)
    btn.pack(side=tk.LEFT)

    hint = ttk.Label(top, text=f"model={model_path.name} | classes={class_names}")
    hint.pack(side=tk.LEFT, padx=(10, 0))

    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
