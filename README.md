# ManosabaMagic · 绘画识别

为 [ManosabaMagic](https://github.com/rubbish-picker/MC-ManosabaMagic-public) 制作的图片分类工具，属于《魔法少女的魔女审判》非官方粉丝作品。项目已停止维护，免费公开源码及 ONNX 模型，不包含训练图片。

## 使用

在 Python 虚拟环境中运行 `python -m pip install -r requirements.txt`。将 `custom_model.onnx` 与 `custom_model.onnx.data` 放在同一目录。

- `python ui_predict.py`：打开单图预测窗口，需要 Tkinter。没有数据集时，界面使用通用类别名。
- `python count_dataset.py`：统计 `dataset/` 下各类别的样本数。
- `python validate.py --data ./dataset`：使用本地数据集验证模型。
- `python train.py`：基于 MobileNet V3 Small 训练并导出模型。运行前请备份已有模型，导出会写入同名文件。

数据按 `dataset/类别名/图片` 组织，类别顺序由 `ImageFolder` 决定。请只使用有权用于训练和验证的图片，遵守平台规则与[原作二创指南](https://manosaba.com/guidelines)。`download_pixiv.py` 是独立的可选脚本，不是预测或训练的前置步骤；登录信息通过环境变量 `PIXIV_PHPSESSID` 或终端隐藏输入提供，不要写入源码。

## 许可

作者：rubbish-picker。项目代码采用 [AGPL-3.0-only](LICENSE)。代码许可不授予原作角色、训练图片或第三方预训练权重的权利。本项目未经原作官方认可或监修。
