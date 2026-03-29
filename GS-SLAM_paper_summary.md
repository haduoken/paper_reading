# GS-SLAM: Dense Visual SLAM with 3D Gaussian Splatting 论文精读

> **论文信息**
> - **标题**: GS-SLAM: Dense Visual SLAM with 3D Gaussian Splatting
> - **作者**: Chi Yan, Delin Qu, Dan Xu, Bin Zhao, Zhigang Wang, Dong Wang, Xuelong Li
> - **机构**: 上海 AI 实验室, 复旦大学, 香港科技大学, 西北工业大学, 中国电信
> - **发表**: CVPR 2024 (Highlight)
> - **论文链接**: https://arxiv.org/abs/2311.11700
> - **项目主页**: https://gs-slam.github.io/
> - **代码**: https://github.com/hebingcau/GS-SLAM-diff-gaussian-rasterization

---

## 目录

1. [研究背景与动机](#1-研究背景与动机)
2. [前置知识: 3D Gaussian Splatting 原理](#2-前置知识-3d-gaussian-splatting-原理)
3. [GS-SLAM 方法详解](#3-gs-slam-方法详解)
4. [位姿优化的梯度推导](#4-位姿优化的梯度推导)
5. [实验结果与分析](#5-实验结果与分析)
6. [消融实验](#6-消融实验)
7. [与后续工作的对比](#7-与后续工作的对比)
8. [局限性与未来方向](#8-局限性与未来方向)
9. [总结](#9-总结)

---

## 1. 研究背景与动机

### 1.1 SLAM 问题定义

同时定位与建图 (Simultaneous Localization and Mapping, SLAM) 是机器人、AR/VR 等领域的核心技术。给定一个连续的 RGB-D 视频流 $\{I_i, D_i\}_{i=1}^M$ 和已知的相机内参 $K \in \mathbb{R}^{3 \times 3}$，SLAM 的目标是同时估计每一帧的相机位姿 $\{P_i\}_{i=1}^N$ 并重建稠密的环境地图。

### 1.2 NeRF-based SLAM 的瓶颈

近年来，基于 NeRF 的隐式表示被广泛引入 SLAM 系统（如 iMAP, NICE-SLAM, CoSLAM, ESLAM），在生成高质量稠密地图方面展现出优势。然而，这些方法面临一个根本性矛盾：

| 对比维度 | NeRF-based SLAM | 期望目标 |
|---------|----------------|---------|
| 渲染方式 | 基于射线的体渲染 (Ray Marching) | — |
| 渲染速度 | 生成全分辨率图像极慢（分钟级） | 实时（>30 FPS） |
| 实际做法 | 只渲染稀疏像素（~100-200 个采样点） | 全分辨率渲染 |
| 带来后果 | 重建的稠密地图缺乏细节和纹理 | 高质量稠密重建 |

**核心矛盾**: 基于射线的体渲染计算代价为 $O(H \times W \times N_{samples})$，其中 $N_{samples}$ 为每条射线的采样点数（通常 64-128 个）。这导致渲染一张 1080p 图像需要进行约 $1920 \times 1080 \times 128 \approx 2.65 \times 10^8$ 次 MLP 查询，远超实时能力。

### 1.3 3D Gaussian Splatting 的突破

3DGS (Kerbl et al., SIGGRAPH 2023) 通过以下设计实现了实时渲染：
- **显式场景表示**: 使用离散的 3D 高斯椭球体而非隐式神经网络
- **Tile-based Rasterization**: 基于 GPU 硬件友好的光栅化管线，无需射线采样
- **无 MLP 推理**: 直接通过高斯参数计算颜色，避免了昂贵的神经网络前向传播

这为 SLAM 系统提供了一个绝佳的机会：**在保持实时性能的同时，实现全分辨率渲染和高质量稠密重建**。

---

## 2. 前置知识: 3D Gaussian Splatting 原理

### 2.1 3D 高斯的数学表示

3DGS 将场景表示为 $N$ 个 3D 高斯的集合：

$$G = \{G_i : (X_i, \Sigma_i, \Lambda_i, Y_i) \mid i = 1, \ldots, N\}$$

每个高斯由以下参数定义：

| 参数 | 符号 | 维度 | 含义 |
|------|------|------|------|
| 位置 | $X_i \in \mathbb{R}^3$ | 3 | 高斯中心在世界坐标系中的位置 |
| 协方差矩阵 | $\Sigma_i \in \mathbb{R}^{3 \times 3}$ | 6 (有效) | 控制高斯的形状和朝向 |
| 不透明度 | $\Lambda_i \in \mathbb{R}$ | 1 | 经过 sigmoid 后的可见度 |
| 球谐系数 | $Y_i \in \mathbb{R}^{12}$ (1阶) 或 $\mathbb{R}^{48}$ (3阶) | 12-48 | 用于视角相关的颜色计算 |

#### 协方差矩阵的参数化

为了确保 $\Sigma$ 是半正定矩阵，将其分解为旋转和缩放的形式：

$$\Sigma = RSS^\top R^\top$$

其中：
- $R \in \mathbb{R}^{3 \times 3}$ 是旋转矩阵（以四元数 $q \in \mathbb{R}^4$ 存储）
- $S = \text{diag}(s_1, s_2, s_3) \in \mathbb{R}^3$ 是缩放向量（三个轴的尺度）

这种分解将 6 个自由度转化为 4 (四元数) + 3 (缩放) = 7 个参数，由优化器学习。

#### 3D 高斯密度函数

$$G(x) = \exp\left(-\frac{1}{2}(x - \mu)^\top \Sigma^{-1}(x - \mu)\right)$$

其中 $\mu$ 为高斯中心，$\Sigma$ 为协方差矩阵。这是一个各向异性的 3D 高斯，可以拉伸和旋转来贴合各种表面形状。

### 2.2 从 3D 到 2D 的投影

给定相机位姿 $P = \{R, t\}$，3D 高斯投影到 2D 图像平面的过程采用 **EWA Splatting** (Elliptical Weighted Average Splatting) 框架：

$$\Sigma' = JP^{-1}\Sigma P^{-\top}J^\top$$

其中 $J$ 是透视投影函数的仿射近似雅可比矩阵：

$$J = \begin{bmatrix} f_x / z_c & 0 & -f_x x_c / z_c^2 \\ 0 & f_y / z_c & -f_y y_c / z_c^2 \end{bmatrix}$$

这里 $(x_c, y_c, z_c)$ 是高斯中心在相机坐标系中的坐标，$f_x, f_y$ 是相机焦距。

**物理含义**: 这个投影过程将 3D 高斯椭球"压扁"成 2D 椭圆，同时保持了局部邻域的加权平均特性，确保了抗锯齿效果。

### 2.3 α-Blending 渲染

渲染是 3DGS 的核心，采用**前到后 (front-to-back) 的 α 混合**：

$$\hat{C} = \sum_{i \in N} c_i \cdot \alpha_i \cdot \prod_{j=1}^{i-1}(1 - \alpha_j)$$

其中：
- $c_i$ 是第 $i$ 个高斯的颜色（通过球谐函数计算）
- $\alpha_i$ 是由不透明度和 2D 高斯密度计算的透明度
- $T_i = \prod_{j=1}^{i-1}(1 - \alpha_j)$ 是累积透射率

**与 NeRF 体渲染的对比**:

| 方面 | NeRF 体渲染 | 3DGS α-Blending |
|------|------------|----------------|
| 采样方式 | 沿射线均匀/分层采样 | 离散高斯排序 |
| 颜色计算 | $c_i = \sigma_i \cdot c_{MLP}(x_i, d)$ | $c_i = c_{SH}(d_i)$ |
| 透明度 | $\alpha_i = 1 - e^{-\sigma_i \delta_i}$ | $\alpha_i = \text{opacity}_i \cdot G_{2D}$ |
| 排序 | 射线方向自然有序 | 需要显式深度排序 |
| 终止条件 | $T < \epsilon$ | $T < \epsilon$ 或遍历完毕 |

类似地，深度图的渲染公式为：

$$\hat{D} = \sum_{i \in N} d_i \cdot \alpha_i \cdot \prod_{j=1}^{i-1}(1 - \alpha_j)$$

其中 $d_i$ 是第 $i$ 个高斯中心的 $z$ 轴深度。

### 2.4 球谐函数 (Spherical Harmonics) 与视角相关颜色

球谐函数是定义在球面上的一组正交基函数，用于高效编码视角相关的颜色变化：

$$c_i(d) = \sum_{l=0}^{L} \sum_{m=-l}^{l} c_l^m \cdot Y_l^m(d)$$

其中 $d$ 是从高斯中心指向相机的单位方向向量，$Y_l^m(d)$ 是球谐基函数，$c_l^m$ 是可学习的系数。

**球谐基函数示例**:

| 度数 ($l$) | 系数数量 | 基函数 | 物理含义 |
|-----------|---------|--------|---------|
| 0 (DC) | 1 | $Y_0^0 = \frac{1}{2}\sqrt{\frac{1}{\pi}}$ | 基础颜色（与视角无关） |
| 1 | 3 | $Y_1^{-1} = \frac{1}{2}\sqrt{\frac{3}{\pi}} y$ | 线性方向变化 |
| 1 | 3 | $Y_1^{0} = \frac{1}{2}\sqrt{\frac{3}{\pi}} z$ | — |
| 1 | 3 | $Y_1^{1} = \frac{1}{2}\sqrt{\frac{3}{\pi}} x$ | — |
| 2 | 5 | (二次项) | 高光/反射效果 |
| 3 | 7 | (三次项) | 细微视角变化 |

- **GS-SLAM 使用 0 阶球谐**（论文中提到使用 1 阶，共 12 个系数 = 3 通道 × (1 DC + 3 一阶)），在跟踪阶段只使用 DC 分量以消除视角相关项的干扰
- 原始 3DGS 使用 0-3 阶（共 48 个系数/通道），以获得更精细的视角相关效果

### 2.5 Tile-Based Rasterization 渲染管线

这是 3DGS 实现实时渲染的关键：

```
输入: 3D Gaussians {G_i}, 相机位姿 P, 图像尺寸 H × W
输出: RGB 图像 C, 深度图 D

步骤:
1. 投影与剔除 (Projection & Culling)
   ├── 将每个 3D 高斯投影到 2D 图像平面
   ├── 剔除不在视锥体内的高斯
   └── 剔除过小的高斯（占像素面积 < 阈值）

2. 分块 (Tiling)
   ├── 将图像划分为 16×16 像素的 tile
   └── 将每个投影后的 2D 高斯分配到它覆盖的 tile 中

3. 排序 (Sorting)
   └── 在每个 tile 内，按深度对高斯进行前到后排序

4. 光栅化 (Rasterization) — 并行执行
   ├── 每个 tile 由一个 GPU block 处理
   ├── tile 内每个像素由一个 thread 处理
   ├── 对每个像素，遍历排序后的高斯：
   │   ├── 计算 2D 高斯密度 → α
   │   ├── 通过 SH 计算颜色 c
   │   ├── 前到后累积: C += c · α · T, T *= (1-α)
   │   └── 当 T < 阈值时提前终止
   └── 输出最终颜色和深度
```

**性能关键点**:
- **两层并行**: tile 级别 + 像素级别并行，充分利用 GPU 的 SIMT 架构
- **Early termination**: 当累积透射率 $T$ 足够小（如 < 1/255）时停止处理
- **显存友好**: 每个 tile 只需存储覆盖它的少量高斯，而非全部
- **无需 MLP**: 直接从参数计算颜色，避免了神经网络推理的瓶颈

### 2.6 自适应密度控制 (Adaptive Density Control)

原始 3DGS 的密度控制策略包含以下操作，每隔一定迭代次数执行：

| 操作 | 条件 | 操作 |
|------|------|------|
| **Clone (克隆)** | 高斯太小且梯度大 | 在原位复制一个相同的高斯 |
| **Split (分裂)** | 高斯太大且梯度大 | 从高斯分布中采样 2 个子高斯，缩放缩小 |
| **Prune (剪枝)** | 不透明度低于阈值 / 高斯过大 | 直接删除 |
| **Reset Opacity** | 周期性重置 | 将所有不透明度压到 0.01 以下 |

#### 密度控制的触发条件

```
if iteration > 500 and iteration % 100 == 0:
    size_threshold = 20 if iteration > 3000 else None
    gaussians.densify_and_prune(0.0002, 0.005, scene_extent, size_threshold)
```

#### Clone 操作细节

**条件**: 梯度 $\geq$ 0.0002 且 最大缩放 $\leq$ 0.01 × 场景范围

复制所有属性（位置、颜色、不透明度、旋转、缩放），不做任何修改。直觉是：小高斯有大的重建误差，说明该区域需要更多覆盖。

#### Split 操作细节

**条件**: 梯度 $\geq$ 0.0002 且 最大缩放 $>$ 0.01 × 场景范围

```python
# 从父高斯分布中采样 2 个子高斯
stds = get_scaling[selected]  # 父高斯的缩放作为标准差
samples = torch.normal(mean=0, std=stds)  # 采样偏移量
# 通过旋转矩阵变换采样点
new_xyz = R @ samples + parent_xyz
# 缩放缩小为原来的 1/(0.8×2) ≈ 62.5%
new_scaling = log(scaling / 1.6)
```

分裂后删除父高斯。两个子高斯覆盖与父高斯相似的空间范围，但提供更精细的表示。

#### Prune 操作细节

删除满足以下任一条件的高斯：
1. 不透明度 $<$ 0.005
2. 屏幕空间半径 $>$ 20 像素 且 世界空间缩放 $>$ 0.1 × 场景范围
3. 世界空间缩放 $>$ 0.1 × 场景范围

#### Opacity Reset

每 3000 次迭代执行一次，将所有不透明度压到 0.01 以下，并重置 Adam 优化器的动量状态。这防止了大量低不透明度 "浮游" 高斯在空白区域累积。

### 2.7 CUDA 渲染管线实现细节

3DGS 的 CUDA 实现分为 5 个阶段，充分利用 GPU 并行性：

```
阶段 1: Preprocess (预处理)
├── 线程配置: 256 threads/block, 1 thread/Gaussian
├── 视锥剔除 (z > 0.2)
├── 3D → 2D 投影, 协方差计算
├── 屏幕空间半径 = ceil(3 × sqrt(max_eigenvalue))  // 3σ 范围
├── 计算覆盖的 tile 范围
└── SH → RGB 颜色计算

阶段 2: Key-Value Generation
├── 1 thread/Gaussian
└── 发射 (tile_id | depth, gaussian_id) 键值对

阶段 3: Sorting (排序)
└── CUB Radix Sort: 按 (tile_id, depth) 排序 → tile 内前到后顺序

阶段 4: Tile Range Identification
└── 扫描排序列表，找到每个 tile 的 Gaussian 起止范围

阶段 5: Per-Tile Rendering (逐 tile 渲染)
├── 线程配置: 16×16 = 256 threads/block, 1 block/tile, 1 thread/pixel
├── 共享内存 (__shared__) 批量加载 Gaussian 数据
├── 前到后 α-blending
├── Early termination: T < 0.0001
└── atomicAdd 累积梯度 (反向传播)
```

**反向传播**采用**从后到前**的重遍历策略：

```cpp
// 从 T_final 开始，反推每个高斯的梯度
for (contributor = last_contributor; contributor >= 0; contributor--) {
    T = T / (1.0f - alpha);  // 恢复 T_i 从 T_{i+1}
    // α 梯度
    dL_dalpha = T * (dL_dcolor - accumulated_color_gradient);
    // 协方差梯度 (conic 矩阵)
    dL_dconic.x += -0.5f * dL_dG * d.x * d.x;
    dL_dconic.y += -0.5f * dL_dG * d.x * d.y;
    dL_dconic.z += -0.5f * dL_dG * d.y * d.y;
    // atomicAdd 累加 (一个高斯影响多个像素)
    atomicAdd(&dL_dopacity[id], G * dL_dalpha);
}
```

**内存管理**采用 chunk-based 分配策略，所有缓冲区 128 字节对齐，减少 bank conflict。

### 2.8 球谐函数 (SH) 的 CUDA 实现

3DGS 使用的 SH 常数和求值公式：

```cpp
// SH 常数
C0 = 0.28209479177387814                    // 度 0
C1 = 0.4886025119029199                     // 度 1
C2 = {1.092548, -1.092548, 0.315392,       // 度 2
      -1.092548, 0.546274}
C3 = {-0.590044, 2.890611, -0.457046,      // 度 3
       0.373176, -0.457046, 1.445306,
      -0.590044}

// SH 求值
color = C0 * sh[0];                                    // DC
color += C1 * (-y * sh[1] + z * sh[2] - x * sh[3]);  // 度 1
color += C2[0]*xy*sh[4] + C2[1]*yz*sh[5]              // 度 2
       + C2[2]*(2zz-xx-yy)*sh[6] + C2[3]*xz*sh[7]
       + C2[4]*(xx-yy)*sh[8];
// ... 度 3 类似
color += 0.5;  // SH 输出偏移
color = max(color, 0.0);  // 确保非负
```

RGB 颜色初始化为 SH 系数: `sh_coefficients = (rgb - 0.5) / C0`

训练中渐进式激活: 从度 0 开始，每 1000 次迭代提升 1 阶，直到最大度（默认 3）。

---

## 3. GS-SLAM 方法详解

### 3.1 系统整体架构

GS-SLAM 系统包含三个核心模块，并行执行：

```
输入帧 {I_t, D_t}
    │
    ├── [Tracking 线程] ─── 相机位姿估计 P_t
    │       │
    │       └── Coarse-to-fine 位姿优化
    │
    ├── [Mapping 线程] ─── 场景地图更新 G
    │       │
    │       ├── 自适应高斯扩展策略 (添加/删除)
    │       └── 优化高斯参数 (RGB-D 损失)
    │
    └── [Bundle Adjustment] ─── 联合优化位姿和地图
            │
            └── 随机选 K=10 个关键帧联合优化
```

### 3.2 场景初始化

在第一帧，GS-SLAM 通过以下步骤初始化 3D 高斯：

1. 从 $H \times W$ 分辨率的深度图 $D$ 中均匀采样一半像素 ($HW/2$ 个)
2. 将采样的 2D 像素 $(u, v)$ 连同深度 $D(u,v)$ 反投影到 3D 空间：
   $$X = K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} \cdot D(u,v)$$
3. 用反投影的 3D 点创建高斯：

$$\{G_i = (X_i, \Sigma_{init}, \Lambda_{init}, C_i) \mid i = 1, \ldots, M\}$$

其中 $M = HW/2$，$\Sigma_{init}$ 根据空间点密度自适应设置，$\Lambda_{init}$ 为预定义值，$C_i$ 直接用观测颜色初始化球谐 DC 分量。

**为什么只初始化一半像素？** 留出空间供后续的自适应密度控制（split/clone）添加新高斯，以捕获初始采样遗漏的几何细节。

### 3.3 自适应 3D 高斯扩展策略 (核心创新)

这是 GS-SLAM 将 3DGS 从"静态物体合成"扩展到"整场景在线重建"的关键。

#### 3.3.1 添加步骤 (Adding)

**目标**: 发现并建模新观察到的场景区域。

**流程**:
1. 在每个关键帧，用已有高斯渲染当前视角的 RGB-D 图像
2. 计算每个像素的累积不透明度：
   $$T = \sum_{i \in N} \alpha_i \prod_{j=1}^{i-1}(1 - \alpha_j)$$
3. 将满足以下任一条件的像素标记为"不可靠" $x^{un}$：
   $$T < \tau_T \quad \text{or} \quad |D - \hat{D}| > \tau_D$$
   - $\tau_T$：累积不透明度阈值（覆盖不足的区域）
   - $\tau_D$：深度误差阈值（渲染深度与观测深度差异过大的区域）
4. 将不可靠像素反投影为新的 3D 点，初始化为新高斯

**直觉**: 如果一个像素没有被已有高斯充分覆盖（$T$ 过低），或者渲染出的深度与实际深度差异太大，说明该区域还没有被很好地建模，需要添加新高斯。

#### 3.3.2 删除步骤 (Deleting)

**目标**: 清除噪声高斯（浮在场景表面前方的伪影）。

**流程**:
1. 在添加新高斯之后，检查当前视锥体内所有可见高斯
2. 对每个可见高斯 $G_i$，从相机原点 $o$ 向其位置 $X_i$ 发射一条射线：
   $$r(t) = o + t(X_i - o)$$
3. 找到射线与图像平面交点 $(u, v)$ 对应的观测深度 $D(u,v)$
4. 将交点的 3D 世界坐标计算为 $P_{uv}$
5. 如果高斯浮在表面前方（深度差异超过阈值 $\gamma$），则大幅降低其不透明度：

$$G_i: \Lambda_i \Rightarrow G_i: \eta \Lambda_i, \quad \text{if } D - \text{dist}(X_i, P_{uv}) > \gamma$$

其中 $\eta \ll 1$（远小于 1 的衰减因子），$\gamma$ 是深度容差超参数。

**直觉**: 如果一个高斯位于场景真实表面之前（即比它所在像素的观测深度更近），它就是漂浮的噪声高斯，会降低渲染质量和跟踪精度。通过大幅降低其不透明度，可以在后续优化中自然淘汰它。

### 3.4 由粗到精的相机位姿跟踪 (核心创新)

#### 3.4.1 问题定义

给定当前帧的 RGB 图像 $I$，找到最优相机位姿 $P = \{R, t\}$：

$$\min_{R, t} \mathcal{L}_{track} = \sum_{m=1}^{M} |C_m - \hat{C}_m|_1$$

其中 $\hat{C}_m$ 是用位姿 $P$ 和场景高斯 $G$ 渲染出的颜色，$M$ 是采样的像素数量。

位姿初始化采用**匀速运动假设** (constant velocity assumption):
$$P^{(0)} = P_{t-1} \cdot (P_{t-1})^{-1} P_{t-2}$$

#### 3.4.2 粗阶段 (Coarse Stage)

1. 在 $H/2 \times W/2$ 的低分辨率下渲染图像
2. 在均匀采样的稀疏像素上计算跟踪损失
3. 使用 Adam 优化器迭代 $T_c$ 次，得到粗位姿 $P_c$

**优势**: 低分辨率渲染速度更快，且对图像细节伪影不敏感，避免被噪声干扰。

#### 3.4.3 精阶段 (Fine Stage)

1. 利用粗位姿 $P_c$ 和深度观测 $D$，**筛选可靠高斯**：

$$G_{selected} = \{G_i \mid G_i \in G \text{ and } |D_i - d_i| \leq \varepsilon\}$$

   其中 $D_i$ 是高斯投影位置的深度观测值，$d_i$ 是高斯实际深度，$\varepsilon$ 是阈值。

2. 仅用可靠高斯渲染全分辨率图像：
   $$\hat{I}_f = \mathcal{F}(u, v, G_{selected})$$

3. 在全分辨率图像上进一步优化位姿 $T_f$ 次迭代

**关键设计**: 精阶段排除了深度不一致的高斯，这些高斯往往是噪声伪影，会引入错误的梯度方向。通过只使用"可靠"高斯进行渲染和优化，精阶段能提供更准确的位姿估计。

#### 3.4.4 算法伪代码

```
Algorithm 1: Coarse-to-fine pose optimization

Input: 3D Gaussians G, current frame I, depth D, intrinsics K
Output: Refined camera pose P

// 初始化
P^(0) ← constant_velocity_prediction(P_{t-1}, P_{t-2})

// 粗阶段
for i_c < T_c do
    Î_c ← Rasterize(G, P^(i_c), H/2, W/2)    // 低分辨率渲染
    L ← Loss(I_c, Î_c)                         // L1 颜色损失
    P^(i_c+1) ← Adam(∇L)                        // 梯度下降
end for

// 筛选可靠高斯
G_selected ← ReliableGS(G, P^(T_c), D, ε)

// 精阶段
for i_f < T_f do
    Î_f ← Rasterize(G_selected, P^(i_c+i_f), H, W)  // 全分辨率渲染
    L ← Loss(I_f, Î_f)
    P^(i_c+i_f+1) ← Adam(∇L)
end for

return P
```

### 3.5 建图优化 (Mapping)

在每个关键帧，执行以下优化：

**损失函数**:
$$\mathcal{L}_{mapping} = \mathcal{L}_c + \mathcal{L}_d = \sum_{m=1}^{HW} |C_m - \hat{C}_m| + \sum_{m=1}^{HW} |D_m - \hat{D}_m|$$

**优化器设置**:

| 参数 | 学习率 | 衰减策略 |
|------|--------|---------|
| 位置 $X$ | $1.6 \times 10^{-5} \to 1.7 \times 10^{-7}$ | 指数衰减，100 步 |
| 球谐系数 $Y$ | $5 \times 10^{-4}$ | 固定 |
| 不透明度 $\Lambda$ | $1 \times 10^{-2}$ | 固定 |
| 缩放 $S$ | $2 \times 10^{-4}$ | 固定 |
| 旋转 $R$ | $4 \times 10^{-5}$ | 固定 |

**密度控制**: 在 100 次总迭代中，前 70 次每 10 次迭代执行一次高斯的 split/clone 操作。

### 3.6 Bundle Adjustment

为了全局一致性，GS-SLAM 还执行 Bundle Adjustment：

1. 从关键帧数据库中随机选取 $K = 10$ 个关键帧
2. **前半迭代**: 只优化场景表示 $S$（高斯参数）
3. **后半迭代**: 同时优化位姿 $P$ 和场景表示 $S$

**损失函数**:
$$\mathcal{L}_{BA} = \frac{1}{K} \sum_{k=1}^{K} \sum_{m=1}^{HW} |D_m - \hat{D}_m|_1 + \lambda_m |C_m - \hat{C}_m|_1$$

**设计考量**: 前半只优化场景表示是为了让场景先"稳定下来"，然后再联合优化位姿，避免不稳定的高斯对位姿优化产生负面影响。

### 3.7 关键帧选择

GS-SLAM 基于以下两个条件选择关键帧：
1. **可靠区域比例**: 当前观测图像中可靠区域占整体图像的比例
2. **运动阈值**: 当前跟踪帧与最近关键帧的位姿差异超过阈值 $\mu_k$

- Replica 数据集: $\mu_k = 30$, 跟踪 10 次迭代, 建图 100 次迭代
- TUM-RGBD 数据集: $\mu_k = 5$, 跟踪 30 次迭代（更困难的场景）

---

## 4. 位姿优化的梯度推导

### 4.1 问题设定

位姿 $P = \{R, t\}$ 的参数化为四元数 $q \in \mathbb{R}^4$ 和平移 $t \in \mathbb{R}^3$。四元数到旋转矩阵的转换：

$$R = 2\begin{bmatrix}
\frac{1}{2} - (q_j^2 + q_k^2) & q_iq_j - q_rq_k & q_iq_k + q_rq_j \\
q_iq_j + q_rq_k & \frac{1}{2} - (q_i^2 + q_k^2) & q_jq_k - q_rq_i \\
q_iq_k - q_rq_j & q_jq_k + q_rq_i & \frac{1}{2} - (q_i^2 + q_j^2)
\end{bmatrix}$$

### 4.2 链式法则推导

根据渲染公式 (Eq. 4)，相机位姿 $P$ 的梯度与三个中间变量相关：
1. 投影后的 2D 协方差 $\Sigma'$
2. 颜色 $c_i$
3. 投影坐标 $m_i$

通过链式法则展开：

$$\frac{\partial \mathcal{L}_c}{\partial P} = \frac{\partial \mathcal{L}_c}{\partial C} \cdot \frac{\partial C}{\partial P} = \frac{\partial \mathcal{L}_c}{\partial C}\left(\frac{\partial C}{\partial c_i}\frac{\partial c_i}{\partial P} + \frac{\partial C}{\partial \alpha_i}\frac{\partial \alpha_i}{\partial P}\right)$$

### 4.3 关键简化

#### 简化 1: 消除颜色梯度项

$$\frac{\partial C}{\partial c_i}\frac{\partial c_i}{\partial P} = 0$$

**原因**: 在跟踪阶段，GS-SLAM 只使用视角无关的颜色分量（球谐 DC 分量），因此 $\frac{\partial c_i}{\partial P} = 0$。

#### 简化 2: 忽略协方差梯度项

$$\frac{\partial \alpha_i}{\partial \Sigma'} \cdot \frac{\partial (JP^{-1}\Sigma P^{-\top}J^\top)}{\partial P} \approx 0$$

**原因**: 在建图过程中，过大的 3D 高斯通过 delete/split/clone 操作被控制，使得 $\Sigma$ 的幅度足够小。因此协方差对位姿的梯度贡献可以忽略。

#### 保留项: 投影坐标梯度（最确定项）

最终简化后的梯度公式：

$$\frac{\partial \mathcal{L}_c}{\partial P} \approx \frac{\partial \mathcal{L}_c}{\partial C} \cdot \frac{\partial C}{\partial \alpha_i} \cdot \frac{\partial \alpha_i}{\partial m_i} \cdot \frac{\partial(KPX_i)}{\partial P \cdot d_i}$$

其中 $\frac{\partial(KPX_i)}{\partial P \cdot d_i}$ 是投影坐标对位姿的雅可比，是位姿估计中最具确定性的分量。

### 4.4 翻译和旋转的梯度

#### 翻译梯度

$$\frac{\partial m_i}{\partial t} = \frac{\partial m_i}{\partial X_i^c} = \begin{bmatrix} f_x/z^c & 0 & -f_x x^c/z^{c2} \\ 0 & f_y/z^c & -f_y y^c/z^{c2} \end{bmatrix}$$

#### 旋转梯度

旋转四元数的每个分量对相机坐标系的梯度：

$$\frac{\partial X_i^c}{\partial q_r} = 2\begin{bmatrix} 0 & -q_k y & q_j z \\ q_k x & 0 & -q_i z \\ -q_j x & q_i y & 0 \end{bmatrix}$$

$$\frac{\partial X_i^c}{\partial q_i} = 2\begin{bmatrix} 0 & q_j y & q_k z \\ q_j x & -2q_i y & -q_r z \\ -q_k x & q_r y & -2q_i z \end{bmatrix}$$

（类似地，$q_j$ 和 $q_k$ 也有对应的梯度矩阵）

### 4.5 深度损失的梯度

深度渲染采用与颜色相同的 α-blending 机制，因此反向传播类似：

$$\frac{\partial D}{\partial \alpha_i} = d_i \prod_{j=1}^{i-1}(1-\alpha_j) - \sum_{k=i+1}^{n} d_k \alpha_k \prod_{\substack{j=1 \\ j \neq i}}^{k-1}(1-\alpha_j)$$

$$\frac{\partial D}{\partial d_i} = \alpha_i \prod_{j=1}^{i-1}(1-\alpha_j)$$

---

## 5. 实验结果与分析

### 5.1 数据集与评价指标

| 数据集 | 场景数 | 类型 | 用途 |
|--------|--------|------|------|
| Replica | 8 | 室内合成 | 定位/重建/渲染 |
| TUM-RGBD | 3 | 室内真实 | 定位 |

| 指标 | 含义 | 越低/高越好 |
|------|------|-----------|
| ATE RMSE (cm) | 绝对轨迹误差 | ↓ |
| Depth L1 (cm) | 深度重建误差 | ↓ |
| Precision (%) | 重建精度 | ↑ |
| Recall (%) | 重建召回率 | ↑ |
| F1 (%) | 精度与召回的调和平均 | ↑ |
| PSNR (dB) | 峰值信噪比 | ↑ |
| SSIM | 结构相似性 | ↑ |
| LPIPS | 感知相似性 | ↓ |
| FPS | 帧率 | ↑ |

### 5.2 定位精度 (Replica)

| 方法 | Rm0 | Rm1 | Rm2 | Off0 | Off1 | Off2 | Off3 | Off4 | Avg |
|------|-----|-----|-----|------|------|------|------|------|-----|
| Point-SLAM | 0.56 | 0.47 | 0.30 | 0.35 | 0.62 | 0.55 | 0.72 | 0.73 | 0.54 |
| NICE-SLAM | 0.97 | 1.31 | 1.07 | 0.88 | 1.00 | 1.06 | 1.10 | 1.13 | 1.06 |
| Vox-Fusion | 1.37 | 4.70 | 1.47 | 8.48 | 2.04 | 2.58 | 1.11 | 2.94 | 3.09 |
| ESLAM | 0.71 | 0.70 | 0.52 | 0.57 | 0.55 | 0.58 | 0.72 | 0.63 | 0.63 |
| CoSLAM | 0.70 | 0.95 | 1.35 | 0.59 | 0.55 | 2.03 | 1.56 | 0.72 | 1.00 |
| **GS-SLAM (Ours)** | **0.48** | 0.53 | **0.33** | 0.52 | **0.41** | 0.59 | **0.46** | 0.70 | **0.50** |

- GS-SLAM 平均 ATE 0.50cm，比第二好的 Point-SLAM (0.54cm) 低 0.04cm
- 在 8 个场景中，7 个达到最优或第二
- **系统帧率 8.34 FPS**，比 Point-SLAM (0.42 FPS) 快约 **20 倍**

### 5.3 渲染质量 (Replica)

| 方法 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | 渲染 FPS ↑ |
|------|------------|--------|---------|-----------|
| NICE-SLAM | 24.42 | 0.809 | 0.233 | 0.30 |
| Vox-Fusion | 24.41 | 0.801 | 0.236 | 3.88 |
| CoSLAM | 30.24 | 0.939 | 0.252 | 3.68 |
| ESLAM | 29.08 | 0.929 | 0.336 | 2.82 |
| **GS-SLAM (Ours)** | **34.27** | **0.975** | **0.082** | **386.91** |

**核心亮点**:
- PSNR 比第二好的 CoSLAM 高出 **4.03 dB**
- 渲染帧率 **386 FPS**，比第二好的 Vox-Fusion (3.88 FPS) 快约 **100 倍**
- LPIPS 仅 0.082，远优于所有对比方法

### 5.4 地图重建 (Replica)

| 方法 | Depth L1 (cm) ↓ | Precision (%) ↑ | Recall (%) ↑ | F1 (%) ↑ |
|------|----------------|----------------|-------------|---------|
| NICE-SLAM | 2.97 | 44.10 | 43.69 | 43.86 |
| Vox-Fusion | 2.46 | 55.73 | 49.13 | 52.20 |
| CoSLAM | 2.59 | 73.26 | 66.58 | 69.74 |
| ESLAM | 2.08 | 73.27 | **84.23** | **78.29** |
| **GS-SLAM** | **1.16** | **74.00** | 67.63 | 70.15 |

- GS-SLAM 在 Depth L1 (1.16cm) 和 Precision (74.0%) 上达到最优
- 在 Recall 和 F1 上与 ESLAM 可比，但 ESLAM 的 Precision 较低

### 5.5 TUM-RGBD 定位

| 方法 | fr1_desk | fr2_xyz | fr3_off | Avg |
|------|---------|---------|---------|-----|
| ORB-SLAM2 | 1.6 | 0.4 | 1.0 | **1.0** |
| ESLAM | 2.3 | 1.1 | 2.4 | **2.0** |
| CoSLAM | 2.7 | 1.9 | 2.6 | 2.4 |
| Point-SLAM | 2.6 | 1.3 | 3.2 | 2.4 |
| **GS-SLAM** | 3.3 | **1.3** | 6.6 | 3.7 |

- 在 fr3_off 序列上表现不佳 (6.6cm)，这可能是因为该序列的深度图质量较差
- 与传统方法 (ORB-SLAM2: 1.0cm) 仍有差距

### 5.6 运行效率与内存

| 方法 | 系统 FPS | 跟踪 (ms×it) | 建图 (ms×it) | 场景内存 |
|------|---------|-------------|-------------|---------|
| Point-SLAM | 0.42 | 0.06 × 40 | 34.81 × 300 | 55.42 MB |
| NICE-SLAM | 2.91 | 6.64 × 10 | 28.63 × 60 | 48.48 MB |
| CoSLAM | 16.64 | 6.01 × 10 | 13.18 × 10 | — |
| ESLAM | 13.42 | 6.85 × 8 | 19.87 × 15 | 27.12 MB |
| **GS-SLAM** | **8.34** | 11.9 × 10 | 12.8 × 100 | 198.04 MB |

- GS-SLAM 不使用任何 MLP 解码器（0 个可学习参数），场景完全由 3D 高斯显式表示
- 内存消耗 198 MB，约为 NICE-SLAM 的 4 倍，主要来自球谐系数
- Light 版本（零阶球谐）可将内存降至约 20-50 MB

---

## 6. 消融实验

### 6.1 自适应扩展策略消融 (Replica #Room0)

| 设置 | ATE (cm) ↓ | Recall (%) ↑ | PSNR (dB) ↑ |
|------|-----------|-------------|------------|
| w/o add | ✗ (崩溃) | ✗ | ✗ |
| w/o delete | 0.58 | 49.32 | 31.22 |
| **w/ add & delete (Full)** | **0.48** | **61.29** | **31.56** |

**分析**:
- 去除 add 步骤系统完全崩溃，因为原始 3DGS 的密度控制无法处理在线建图任务（缺少准确的点云输入）
- 去除 delete 步骤导致 Recall 从 61.29% 降至 49.32%，ATE 从 0.48 升至 0.58cm
- 大量漂浮高斯引入了不正确的监督信号，影响优化质量

### 6.2 Coarse-to-fine 跟踪消融 (Replica #Room0)

| 设置 | ATE (cm) ↓ | Recall (%) ↑ | PSNR (dB) ↑ |
|------|-----------|-------------|------------|
| Coarse only | 0.91 | 57.54 | 29.13 |
| Fine only | 0.49 | 59.18 | 30.84 |
| **Coarse-to-fine (Full)** | **0.48** | **61.29** | **31.56** |

**分析**:
- 仅用 Fine 跟踪在某些场景 (Room2) 上 ATE 飙升至 5.59cm，因为伪影和噪声导致位姿漂移
- 仅用 Coarse 跟踪精度较低 (0.91cm)，因为低分辨率丢失了细节信息
- Coarse-to-fine 结合了两者的优势：粗阶段提供鲁棒的初始位姿，精阶段提供精细的修正

### 6.3 深度监督消融 (Replica #Room0)

| 设置 | ATE (cm) ↓ | Precision (%) ↑ | PSNR (dB) ↑ |
|------|-----------|----------------|------------|
| w/o Depth | 0.80 | 14.28 | 29.76 |
| **w/ Depth** | **0.48** | **64.58** | **31.56** |

深度监督将 Precision 从 14.28% 提升到 64.58%，验证了几何约束对高质量重建的重要性。

---

## 7. 与后续工作的对比

GS-SLAM 开创了 3DGS-based SLAM 的研究方向。值得注意的是，2023 年 11-12 月期间，**五篇 3DGS-based SLAM 工作几乎同时出现**（均在 CVPR 2024 发表），标志着这一研究方向的爆发。

### 7.1 同期工作对比 (CVPR 2024)

| 方法 | ArXiv | 发表 | 输入 | 关键创新 |
|------|-------|------|------|---------|
| **GS-SLAM** | 2311.11700 | CVPR 2024 **Highlight** | RGB-D | Coarse-to-fine 跟踪、自适应高斯扩展 |
| **Photo-SLAM** | 2311.16728 | CVPR 2024 | Mono/Stereo/RGB-D | ORB-SLAM3 跟踪 + 3DGS 建图、Hyper Primitives、高斯金字塔训练 |
| **SplaTAM** | 2312.02126 | CVPR 2024 | RGB-D | Silhouette mask 密度控制、简洁统一的 3DGS-only 架构 |
| **Gaussian Splatting SLAM** | 2312.06741 | CVPR 2024 **Highlight** | Mono/RGB-D | 首个单目 3DGS SLAM、几何验证与正则化 |
| **COLMAP-Free 3DGS** | 2312.07504 | ECCV 2024 | Mono | 无需 SfM 预处理、单目深度估计驱动 |

#### GS-SLAM vs. SplaTAM

| 方面 | GS-SLAM | SplaTAM |
|------|---------|---------|
| 跟踪 | Coarse-to-fine (两阶段) | 单阶段可微光栅化 |
| 密度控制 | 自适应 add/delete (基于累积不透明度+深度) | Silhouette mask + 原始 3DGS split/clone |
| 位姿梯度 | 解析推导，简化了协方差梯度 | 标准反向传播 |
| 帧率 | 8.34 FPS | ~3 FPS (原始) |
| 开源 | 非官方重实现 | 完整开源 |
| 关键优势 | 更高渲染质量 (PSNR 34.27 vs ~30) | 架构更简洁，代码质量高 |

#### GS-SLAM vs. Photo-SLAM

Photo-SLAM 采用了**解耦设计**：用经典的 ORB-SLAM3 进行位姿跟踪，用 3DGS 进行建图。这避免了端到端优化中位姿漂移的问题，引入了"Hyper Primitives"（带 ORB 特征的点云），并使用高斯金字塔进行渐进式训练。声称 PSNR 比先前工作高 30%，甚至可在 Jetson AGX Orin 上运行。代码已开源：https://github.com/HuajianUP/Photo-SLAM

#### GS-SLAM vs. Gaussian Splatting SLAM (Imperial College)

该方法是最早的**单目** 3DGS SLAM，通过直接优化相机位姿对齐 3D 高斯渲染。引入了几何验证（geometric verification）和正则化策略来处理增量重建中的不确定性。运行在 3 FPS，扩展到 RGB-D 后性能进一步提升。

### 7.2 后续改进工作 (2024-2025)

| 方法 | 年份 | 发表 | 特点 | 代码 |
|------|------|------|------|------|
| MonoGS | 2024 | ECCV 2024 | 高效单目 3DGS SLAM | [GitHub](https://github.com/MrNeRF/MonoGS) |
| Splat-SLAM | 2024 | ECCV 2024 | 首个 RGB-only SLAM + 全局位姿/深度优化 | [GitHub](https://github.com/eriksandstroem/Splat-SLAM) |
| MGS-SLAM | 2024 | RA-L 2024 | 稀疏 VO 跟踪 + 3DGS 建图 + MVS 深度 | — |
| WildGS-SLAM | 2025 | CVPR 2025 | 动态环境单目 GS SLAM | [GitHub](https://github.com/Jiahui818/WildGS-SLAM) (572★) |
| HI-SLAM2 | 2025 | IEEE TRO 2025 | 几何感知单目 GS SLAM + 回环检测 | — |
| GigaSLAM | 2025 | — | 首个公里级室外 3DGS SLAM | — |
| Deblur-SLAM | 2025 | — | 从运动模糊输入进行 3DGS SLAM | — |
| SEGS-SLAM | 2025 | ICCV 2025 | 结构增强 + 外观嵌入 | — |
| Splat-LOAM | 2025 | ICCV 2025 | LiDAR + 3DGS 融合 | — |
| FlashGS | 2025 | CVPR 2025 | 大规模高分辨率场景渲染加速 | — |

### 7.3 3DGS-SLAM 的演进趋势

```
GS-SLAM (2023.11) — 首个 3DGS SLAM (RGB-D, CVPR 2024 Highlight)
    │
    ├── SplaTAM (2023.12) — 简洁开源架构, 成为社区基准
    │
    ├── Gaussian Splatting SLAM (2023.12) — 首个单目扩展
    │
    ├── Photo-SLAM (2023.11) — ORB跟踪 + 3DGS建图 (解耦设计)
    │
    ├── MonoGS (2024) — 高效单目
    │
    ├── Splat-SLAM (2024) — RGB-only + 全局优化
    │
    ├── WildGS-SLAM (2025) — 动态环境
    │
    ├── HI-SLAM2 (2025) — 回环检测
    │
    ├── GigaSLAM (2025) — 公里级室外大场景
    │
    └── Splat-LOAM (2025) — LiDAR 融合
```

**核心趋势**: 从 RGB-D 室内小场景 → 单目/RGB-only → 动态环境 → 大规模室外场景，逐步扩展 3DGS-SLAM 的适用范围。

---

## 8. 局限性与未来方向

### 8.1 深度数据依赖

GS-SLAM 严重依赖高质量的深度输入。在 TUM-RGBD 的 fr3_off 序列上 ATE 达到 6.6cm，远高于其他序列，原因在于该序列的深度图质量较差。

**影响链**: 深度质量差 → 不可靠像素判断不准确 → 添加/删除高斯策略失效 → 场景建模质量下降 → 位姿估计漂移。

### 8.2 内存消耗

| 组件 | 内存占比 | 原因 |
|------|---------|------|
| 球谐系数 | 主要部分 | 1阶 SH: 12 维/高斯; 3阶: 48 维/高斯 |
| 位置/协方差 | 次要部分 | 3D 位置 + 四元数 + 缩放 |
| 不透明度 | 最小 | 1 维/高斯 |

Replica Room0 场景消耗 198 MB，约为 NICE-SLAM 的 4 倍。论文提出 Light 版本（零阶 SH）可降至 18-22 MB，但会有一定的渲染质量损失。

### 8.3 无法直接生成 Mesh

3DGS 没有密度场表示，无法像 NeRF 那样用 Marching Cubes 直接提取表面。GS-SLAM 借助 TSDF-Fusion 间接生成 mesh：

```
GS-SLAM 建图结果 (3D Gaussians + 相机位姿)
    │
    ├── 方法 1: TSDF-Fusion (论文采用)
    │   └── 用渲染深度 + 位姿构建 TSDF，再提取 mesh
    │   └── 优点: 成熟稳定; 缺点: 多了一步转换
    │
    ├── 方法 2: Gaussian Marching Cubes
    │   └── 直接从高斯提取等值面
    │   └── 效果不理想（论文尝试过）
    │
    └── 方法 3: Poisson Surface Reconstruction
        └── 从高斯中心点云重建
        └── 可能丢失细节
```

### 8.4 位姿估计精度

与传统 SLAM 方法（如 ORB-SLAM2: 1.0cm ATE on TUM）相比，GS-SLAM 的定位精度仍有差距。这主要是因为：
- 缺乏成熟的特征匹配和回环检测机制
- 仅使用光度损失进行跟踪，没有几何约束（如 ICP）
- 噪声高斯对位姿优化的干扰

### 8.5 未来改进方向

1. **内存优化**: 通过量化 (quantization) 和聚类 (clustering) 压缩高斯表示
2. **大规模场景**: 当前主要在室内小场景验证，需要扩展到室外大场景
3. **纯 RGB 输入**: 消除对深度传感器的依赖
4. **闭环检测**: 引入全局一致性约束
5. **动态场景**: 扩展到包含动态物体的场景

---

## 9. 总结

### 9.1 核心贡献

1. **首次将 3D Gaussian Splatting 引入 SLAM 系统**，实现了效率与精度的前所未有的平衡
2. **自适应高斯扩展策略** (add/delete)，将 3DGS 从静态物体合成扩展到在线场景重建
3. **由粗到精的位姿跟踪**，通过筛选可靠高斯提升鲁棒性和效率
4. **位姿解析梯度推导**，实现了端到端的可微位姿优化

### 9.2 性能亮点

| 维度 | 成绩 |
|------|------|
| 定位精度 | Replica 平均 ATE 0.50cm (SOTA) |
| 渲染质量 | PSNR 34.27 dB (比第二高 4.03 dB) |
| 渲染速度 | 386 FPS (比第二快 ~100 倍) |
| 系统帧率 | 8.34 FPS (比 Point-SLAM 快 ~20 倍) |
| 深度重建 | Depth L1 1.16cm (SOTA) |

### 9.3 方法对比总结

| 方法 | 场景表示 | 渲染方式 | 可微性 | 渲染速度 | 精度 |
|------|---------|---------|--------|---------|------|
| iMAP | MLP (隐式) | 体渲染 | 端到端 | 慢 | 中 |
| NICE-SLAM | MLP + 体素网格 | 体渲染 | 端到端 | 慢 | 中 |
| CoSLAM | 联合编码 | 体渲染 | 端到端 | 慢 | 高 |
| Point-SLAM | 神经点云 | 点渲染 | 端到端 | 较慢 | 高 |
| **GS-SLAM** | **3D 高斯** | **光栅化** | **端到端** | **极快** | **高** |

### 9.4 一句话总结

GS-SLAM 通过将 3D Gaussian Splatting 的高效渲染管线引入 SLAM，以显式的 3D 高斯场景表示替代隐式神经网络，实现了实时（8 FPS）的稠密 SLAM，渲染速度比 NeRF-based 方法快 100 倍以上，同时保持了竞争力的定位和重建精度，开创了 3DGS-based SLAM 这一活跃的研究方向。

---

## 参考资料

### 核心论文
1. **GS-SLAM 论文**: https://arxiv.org/abs/2311.11700
2. **GS-SLAM 项目主页**: https://gs-slam.github.io/
3. **原始 3DGS 论文 (Kerbl et al., SIGGRAPH 2023)**: https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/

### 同期工作 (CVPR 2024)
4. **Photo-SLAM**: https://arxiv.org/abs/2311.16728, [代码](https://github.com/HuajianUP/Photo-SLAM)
5. **SplaTAM**: https://arxiv.org/abs/2312.02126, [项目页](https://spla-tam.github.io/)
6. **Gaussian Splatting SLAM (Imperial College)**: https://arxiv.org/abs/2312.06741
7. **COLMAP-Free 3DGS**: https://arxiv.org/abs/2312.07504

### 代码仓库
8. **3DGS 官方代码**: https://github.com/graphdeco-inria/gaussian-splatting (21.2k★)
9. **GS-SLAM 非官方重实现**: https://github.com/hebingcau/GS-SLAM-diff-gaussian-rasterization
10. **Note**: GS-SLAM 官方代码未公开发布

### 后续工作
11. **MonoGS (ECCV 2024)**: https://github.com/MrNeRF/MonoGS
12. **Splat-SLAM (ECCV 2024)**: https://github.com/eriksandstroem/Splat-SLAM
13. **WildGS-SLAM (CVPR 2025)**: https://github.com/Jiahui818/WildGS-SLAM
14. **3DGS-SLAM 文献汇总**: https://github.com/KwanWaiPang/Awesome-3DGS-SLAM

### 技术解读
15. **3DGS 渲染原理解析 (知乎)**: https://zhuanlan.zhihu.com/p/974410291
16. **3DGS 渲染速度分析**: https://www.3dgaussiansplattingcourse.com/understanding_3dgs_rendering_speed.html
17. **SplaTAM 解读 (知乎)**: https://zhuanlan.zhihu.com/p/685625598
18. **GS-SLAM 介绍 (SHLab)**: https://www.shlab.org.cn/news/5443930
