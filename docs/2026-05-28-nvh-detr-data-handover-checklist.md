# 2026-05-28 NVH DETR 项目数据接手清单

## 会议目标

拿到可以启动 Transformer/DETR spectrogram detection 的最小信息包：示例 spectrogram、对应 label、类别定义、数据划分和标注规则。

## 1. 任务定义

- 每个框具体代表什么 NVH 现象？
- 框是否表示 spectrogram 上的局部时间-频率异常区域？
- 一张图里是否可能有多个异常框？
- 是否存在没有异常的 negative images？
- 异常边界模糊时，框应该画紧一点还是包含上下文？

## 2. Spectrogram 图片

- 图片是否已经全部生成？
- 图片格式是什么：PNG、JPG、TIFF？
- 所有图片分辨率是否一致？
- x 轴和 y 轴分别代表什么？
- y 轴是线性频率、log frequency、mel scale，还是其他？
- 图片里是否包含坐标轴、colorbar、标题、边距？
- colormap 和归一化方式是否固定？
- 总共有多少张图？

## 3. Label 和类别

- labels 是否已经存在？
- label 格式是否是 YOLO 格式？
- 每张图是否对应一个 label 文件？
- 没有异常的图片是否也有空 label 文件？
- class names 和 class IDs 是什么？
- 类别是按物理来源、声音模式、严重程度，还是工况定义？
- 我的 DETR 是否应该完全复用你现有的类别定义？
- 有没有一两张已经确认标注正确的示例图？

## 4. 与 YOLO 的关系

这些问题只是为了数据兼容和公平对比，不是我要做 YOLO。

- YOLO label 是否是 `class x_center y_center width height`，并且坐标按图片尺寸归一化？
- 是否有 `classes.txt`、`data.yaml` 或类似类别文件？
- YOLO labels 是否已经人工检查过？
- 我的 DETR 是否可以直接使用同一套 labels，再转换成 COCO 格式？
- 后续比较时是否要使用相同 train/val/test split？

## 5. 数据划分和评价

- 现在是否已有 train/validation/test split？
- 同一段录音或同一工况的数据是否需要放在同一个 split，避免 data leakage？
- 最重要的评价指标是什么：mAP、precision/recall、F1、missed detection、false alarm？
- 是否需要按不同工况分别报告结果？

## 6. 我是否需要参与标注

- 我需要帮忙标哪些图？
- 使用哪个标注工具？
- 新标注导出成什么格式？
- 不确定的框由谁 review？
- 是否先做 20-50 张 pilot labels，再统一规则？

## 7. 会后请他发的最小数据包

- 5-10 张 spectrogram 图片。
- 对应 label 文件。
- class names/class IDs 文件。
- 1 张正确 box overlay 示例图。
- 数据集文件夹结构截图或说明。
- train/val/test split 文件，如果已有。
- spectrogram 生成参数说明，如果有。
- 最好包含：一张无异常图、一张多框图。

## 8. 会后我的第一步

先不训练模型，先做数据 sanity check：

- 读取 5-10 张图。
- 读取 labels。
- 把 boxes 画回 spectrogram。
- 检查 class ID 和 class name 是否一致。
- 把 YOLO labels 转成 COCO JSON。
- 确认转换前后的 boxes 在图上完全一致。

这一步通过后，再开始最小 DETR/Deformable DETR 训练实验。
