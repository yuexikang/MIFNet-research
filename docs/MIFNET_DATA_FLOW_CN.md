# MIFNet 数据流阅读路线

本文按当前 `xfeat_mrsi_manifest.yaml` 的真实训练调用顺序整理。当前主要符号：

- `B=2`：batch size。
- `N0=N1=512`：两张图各保留的 XFeat 关键点数。
- `Cg=64`：XFeat 几何描述子维度。
- `Cs=1280`：DIFT 语义描述子维度。
- `D=256`：MIFNet 内部统一描述子维度。
- `L=10`：MIFNet Transformer 层数。

图像保持宽高比，长边缩放到 768，因此下文用 `H,W`，不假定它们总是 768。

## 一条主线

```text
JSONL manifest
  -> ManifestHomographyDataset.__getitem__
  -> ImagePreprocessor
  -> DataLoader/collate
  -> training.train: data -> GPU
  -> TwoViewPipeline._forward
       |-> XFeat(view0/view1) ------------------- geometry [B,512,64]
       |-> DIFT + grid_sample(view0/view1) ------ relation [B,512,1280]
       `-> MIFNet
            -> geometry projection 64 -> 256
            -> semantic projection 1280 -> 256
            -> semantic self/cross attention
            -> GMM labels [B,512], centers [B,5,256]
            -> semantic + geometry [B,512,256]
            -> 9-layer self/cross Transformer
            -> similarity [B,512,512]
            -> log assignment [B,513,513]
            -> matches0/matches1 [B,512]
  -> HomographyMatcher(H_0to1)
       -> gt_assignment [B,512,512]
       -> gt_matches0/1 [B,512]
  -> MIFNet.loss
       -> multi-layer assignment NLL [B]
       -> token confidence loss [B]
       -> GMM semantic loss [B]
  -> mean over B -> scalar loss -> backward -> optimizer.step
```

## 1. Manifest 到单样本

从 `training/configs/xfeat_mrsi_manifest.yaml` 开始，`data.name=manifest_homography` 会加载
`training/datasets/manifest_homography.py`。

每条 JSONL 记录提供 `image0`、`image1` 和 `gt`。`__getitem__` 输出：

```text
view0.image / view1.image       [3,H,W], float32, RGB, [0,1]
view0.transform / view1.transform [3,3]
H_0to1                         [3,3], 缩放图坐标系
H_0to1_orig                    [3,3], 原图坐标系
```

缩放后的监督矩阵为：

```text
H_pre = T1 @ H_orig @ inverse(T0)
```

## 2. DataLoader 到 GPU

`training/datasets/base_dataset.py::collate` 在最前面增加 batch 维：

```text
view*.image  [3,H,W] -> [B,3,H,W]
H_0to1       [3,3]   -> [B,3,3]
path         str     -> list[str], 长度 B
```

`training/train.py` 的训练循环调用 `batch_to_device`，只把 Tensor 搬到 GPU，路径和场景名仍是 Python 元数据。

## 3. TwoViewPipeline 编排两条特征分支

阅读 `training/models/two_view_pipeline.py::_forward`。它不直接学习特征，而是组织三个子模块：

1. `extract_view` 分别调用 XFeat。
2. `ex_sdfeature_view` 分别调用 DIFT，并在 XFeat 关键点位置采样。
3. 将带 0/1 后缀的特征交给 MIFNet matcher。

进入 matcher 前的核心字典是：

```text
keypoints0/1       [B,512,2]
keypoint_scores0/1 [B,512]
descriptors0/1     [B,512,64]
relation0/1        [B,512,1280]
```

## 4. XFeat 几何分支

阅读 `training/models/extractors/xfeat.py::_forward`。

```text
image [B,3,H,W]
  -> 对齐到 32 倍数 [B,3,H32,W32]
  -> 灰度 CNN
  -> dense feature [B,64,H32/8,W32/8]
  -> keypoint heatmap [B,1,H32,W32]
  -> NMS + top-k
  -> keypoints [B,512,2]
  -> 在 dense feature 上采样
  -> descriptors [B,512,64]
```

该配置中 XFeat `trainable=false`，所以它提供固定几何特征，不参与参数更新。

## 5. DIFT 语义分支

阅读 `training/models/two_view_pipeline.py::sd_feature_extractor.extract_feature`。

DIFT 当前不能批量处理多张 PIL 图，所以代码按 batch 循环：

```text
单图 [3,H,W]
  -> PIL
  -> Stable Diffusion feature [1,1280,96,96]
  -> 将 keypoints [1,512,2] 归一化到 [-1,1]
  -> grid_sample
  -> [1,1280,512]
  -> transpose
  -> relation [1,512,1280]
```

最后沿 batch 拼成 `[B,512,1280]`。DIFT 仅提供语义特征，本配置不更新 Stable Diffusion 权重。

## 6. MIFNet 融合与匹配

阅读 `training/models/matchers/mifnet.py::MIFNet.forward`。

先归一化关键点并生成 Fourier 位置编码。两条特征分支分别投影：

```text
XFeat [B,512,64]    -> geo [B,512,256]
DIFT  [B,512,1280]  -> sem [B,512,256]
```

第 0 层只对 `sem` 做两侧 self-attention 和 cross-attention，然后执行 5 分量 GMM：

```text
sem          [B,512,256]
GMM labels   [B,512]
GMM centers  [B,5,256]
```

之后 `desc = sem + geo`，再经过其余 9 层 self/cross Transformer。训练态保存所有层：

```text
ref_descriptors0/1 [B,10,512,256]
```

最后 `MatchAssignment` 得到：

```text
similarity       [B,512,512]
log_assignment   [B,513,513]
matches0/1       [B,512]
matching_scores0/1 [B,512]
```

`513` 比 `512` 多出的最后一行和最后一列是 dustbin，表示未匹配。

实现注意点：上游 GMM 使用 5 类，但 `compute_intra_inter_loss` 原代码固定遍历 4 类。当前只记录该事实，没有在本次注释工作中改变模型行为。

## 7. 单应矩阵生成离散 GT

阅读顺序：

1. `training/models/matchers/homography_matcher.py`
2. `training/geometry/gt_generation.py::gt_matches_from_homography`

关键点通过 `H_0to1` 双向投影，构建 `[B,512,512]` 重投影距离矩阵。互为最近邻且距离小于 3 px 的点为正匹配：

```text
gt_assignment [B,512,512], bool
gt_matches0   [B,512], -1=未匹配, -2=忽略
gt_matches1   [B,512], -1=未匹配, -2=忽略
```

## 8. Loss 到参数更新

阅读 `training/models/matchers/mifnet.py::loss` 和 `training/models/utils/losses.py`。

NLL 将 GT 正匹配写入 `[B,512,512]` 主区域，将未匹配监督写入 `[B,513,513]` 的最后一行/列。训练使用 10 层深监督，并增加 token confidence 与 GMM 语义损失。每项先得到 `[B]`，最后在 `training/train.py` 中取 batch 均值成为标量并反向传播。

## 9. 根目录推理实现

`models/matcher/base_component.py` 和 `models/matcher/mifnet.py` 是推理侧实现，不是当前训练脚本导入的类。

它的输入格式是：

```text
data["image0"] = {
  keypoints:   [B,N0,2],
  descriptors: [B,N0,input_dim],
  relation:    [B,N0,1280],
  image_size:  [B,2],
}
```

推理版与训练版共享“投影 -> 语义首层 -> 几何语义相加 -> Transformer -> assignment”的结构，但不包含训练版的 GT 生成、GMM loss 和逐层 NLL。

## 推荐阅读顺序

1. `training/configs/xfeat_mrsi_manifest.yaml`
2. `training/datasets/manifest_homography.py`
3. `training/utils/image.py`
4. `training/train.py` 的训练循环
5. `training/models/two_view_pipeline.py`
6. `training/models/extractors/xfeat.py`
7. `training/models/matchers/mifnet.py::forward`
8. `training/models/matchers/homography_matcher.py`
9. `training/geometry/gt_generation.py::gt_matches_from_homography`
10. `training/models/matchers/mifnet.py::loss`
11. `training/models/utils/losses.py`
12. 最后对照 `models/matcher/base_component.py` 与 `models/matcher/mifnet.py` 阅读推理版。
