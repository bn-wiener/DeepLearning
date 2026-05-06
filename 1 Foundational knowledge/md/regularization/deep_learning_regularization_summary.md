# 深度学习正则化总结

正则化是深度学习中**抑制过拟合、提升泛化能力**的一类方法。

一句话理解：

> 正则化不是让模型在训练集上表现最好，而是让模型在没见过的数据上表现更稳定。

---

## 1. 为什么需要正则化？

深度学习模型通常参数很多，表达能力很强。

训练时可能出现：

$$
\text{训练集 loss 很低，但验证集/测试集 loss 很高}
$$

这就是典型的**过拟合**。

例如模型学到的不是数据中的一般规律，而是训练样本里的噪声、偶然特征、异常点。

---

## 2. 正则化的核心思想

正则化的核心是：

$$
\text{在优化训练误差的同时，对模型复杂度进行约束}
$$

原始训练目标通常是：

$$
\min_\theta \mathcal{L}(\theta)
$$

加入正则化后变成：

$$
\min_\theta \mathcal{L}(\theta) + \lambda \Omega(\theta)
$$

其中：

| 符号 | 含义 |
|---|---|
| $\theta$ | 模型参数 |
| $\mathcal{L}(\theta)$ | 原始损失函数 |
| $\Omega(\theta)$ | 正则化项 |
| $\lambda$ | 正则化强度 |

$\lambda$ 越大，对模型约束越强；$\lambda$ 太小则正则化效果不明显。

---

## 3. 正则化到底在约束什么？

本质上，正则化是在控制模型的复杂度。

复杂度可以体现在：

| 复杂度来源 | 解释 |
|---|---|
| 参数过大 | 权重绝对值很大，模型对输入扰动非常敏感 |
| 参数过多 | 模型容量太大，容易记住训练数据 |
| 特征依赖过强 | 模型过度依赖某些局部特征 |
| 训练时间过长 | 后期开始拟合噪声 |
| 数据太少 | 模型没有足够样本学习真实分布 |

---

## 4. L2 正则化 / Weight Decay

这是最常见的正则化方法之一。

L2 正则化在 loss 后面加上参数平方和：

$$
\mathcal{L}_{total}
=
\mathcal{L}_{data}
+
\frac{\lambda}{2}\|\theta\|_2^2
$$

展开为：

$$
\mathcal{L}_{total}
=
\mathcal{L}_{data}
+
\frac{\lambda}{2}\sum_i \theta_i^2
$$

它会惩罚过大的权重。

---

### 4.1 L2 正则化的梯度

对参数 $\theta$ 求导：

$$
\nabla_\theta \mathcal{L}_{total}
=
\nabla_\theta \mathcal{L}_{data}
+
\lambda \theta
$$

所以参数更新变成：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\left(
\nabla_\theta \mathcal{L}_{data}
+
\lambda \theta_t
\right)
$$

展开：

$$
\theta_{t+1}
=
(1-\eta\lambda)\theta_t
-
\eta \nabla_\theta \mathcal{L}_{data}
$$

可以看到，L2 正则化会让参数每次更新时都被乘上一个小于 1 的系数：

$$
1-\eta\lambda
$$

这就是所谓的**权重衰减**。

---

### 4.2 为什么 L2 可以缓解过拟合？

因为过大的权重会让模型函数变得很“陡峭”。

例如一个简单线性模型：

$$
y = wx + b
$$

如果 $w$ 很大，那么输入 $x$ 轻微变化，输出 $y$ 就会剧烈变化。

这意味着模型对噪声非常敏感。

L2 正则化倾向于让权重变小，使模型函数更加平滑，从而提升泛化能力。

---

## 5. L1 正则化

L1 正则化在 loss 后面加参数绝对值之和：

$$
\mathcal{L}_{total}
=
\mathcal{L}_{data}
+
\lambda \|\theta\|_1
$$

也就是：

$$
\mathcal{L}_{total}
=
\mathcal{L}_{data}
+
\lambda \sum_i |\theta_i|
$$

L1 正则化的特点是：**容易让部分参数变成 0**。

因此它常用于：

| 用途 | 说明 |
|---|---|
| 稀疏化 | 让很多权重变成 0 |
| 特征选择 | 不重要的特征对应权重趋近于 0 |
| 模型压缩 | 减少有效参数数量 |

---

## 6. L1 和 L2 的区别

| 对比项 | L1 正则化 | L2 正则化 |
|---|---|---|
| 正则项 | $\lambda \sum_i |\theta_i|$ | $\lambda \sum_i \theta_i^2$ |
| 参数效果 | 更容易产生 0 权重 | 让权重整体变小 |
| 稀疏性 | 强 | 弱 |
| 几何效果 | 倾向稀疏解 | 倾向平滑解 |
| 常见用途 | 特征选择、稀疏模型 | 深度学习中最常用 |
| PyTorch 对应 | 通常手动加 | optimizer 的 `weight_decay` |

深度学习中更常用的是 **L2 / weight decay**。

---

## 7. Dropout 正则化

Dropout 是神经网络中非常经典的正则化方法。

训练时，它会随机将一部分神经元输出置为 0。

例如隐藏层输出为：

$$
h = [h_1, h_2, h_3, h_4]
$$

Dropout 可能随机生成 mask：

$$
m = [1, 0, 1, 0]
$$

于是得到：

$$
\tilde{h} = h \odot m
$$

其中 $\odot$ 表示逐元素相乘。

---

### 7.1 Dropout 的直观理解

Dropout 的核心思想是：

> 不让模型过度依赖某几个神经元。

如果每次训练时都有一部分神经元被随机关闭，那么模型就必须学习更加分散、更加鲁棒的特征表示。

这有点像训练多个子网络，然后做集成。

---

### 7.2 PyTorch 中的 Dropout

```python
import torch
import torch.nn as nn

dropout = nn.Dropout(p=0.5)

x = torch.randn(4, 10)
y = dropout(x)
```

其中：

$$
p = 0.5
$$

表示训练时每个元素有 50% 的概率被置为 0。

注意：

```python
model.train()
```

时 Dropout 生效。

```python
model.eval()
```

时 Dropout 关闭。

---

## 8. Early Stopping

Early Stopping 是一种训练过程中的正则化方法。

它的做法是：

> 如果验证集 loss 连续多轮不再下降，就提前停止训练。

原因是训练后期模型可能开始记忆训练集噪声。

典型现象：

| 阶段 | 训练集 loss | 验证集 loss |
|---|---|---|
| 初期 | 下降 | 下降 |
| 中期 | 继续下降 | 下降变慢 |
| 后期 | 继续下降 | 开始上升 |

验证集 loss 开始上升时，通常说明模型开始过拟合。

---

## 9. 数据增强也是正则化

数据增强本质上也是一种正则化。

例如图像任务中：

| 方法 | 作用 |
|---|---|
| 随机裁剪 | 让模型不依赖固定位置 |
| 随机翻转 | 提升方向鲁棒性 |
| 颜色扰动 | 减少对颜色分布的过拟合 |
| Mixup | 平滑样本边界 |
| CutMix | 强化局部区域鲁棒性 |

数据增强相当于人为扩大训练集，让模型更难死记硬背。

---

## 10. BatchNorm 有没有正则化效果？

BatchNorm 的主要作用不是正则化，而是稳定训练。

但它确实有一定正则化效果。

原因是训练时 BatchNorm 使用 mini-batch 的均值和方差：

$$
\mu_B = \frac{1}{m}\sum_{i=1}^{m}x_i
$$

$$
\sigma_B^2 = \frac{1}{m}\sum_{i=1}^{m}(x_i-\mu_B)^2
$$

不同 batch 的统计量会带来轻微噪声，这种噪声可以减少过拟合。

但不要把 BatchNorm 当成主要正则化手段。

---

## 11. 常见正则化方法总览

| 方法 | 核心思想 | 常见场景 |
|---|---|---|
| L1 正则化 | 让参数稀疏 | 特征选择、稀疏模型 |
| L2 正则化 | 限制权重过大 | 深度学习常用 |
| Weight Decay | 每次更新衰减权重 | PyTorch 优化器常用 |
| Dropout | 随机关闭神经元 | MLP、Transformer 分类头 |
| Early Stopping | 验证集不提升就停止 | 小数据、容易过拟合 |
| 数据增强 | 扩充训练分布 | 图像、语音、文本 |
| Label Smoothing | 不让标签过度自信 | 分类任务 |
| BatchNorm | 训练稳定，也有轻微正则化 | CNN、MLP |
| 参数共享 | 减少自由参数 | CNN、RNN、Transformer |
| 噪声注入 | 提升鲁棒性 | AutoEncoder、鲁棒训练 |

---

## 12. PyTorch 中如何使用正则化？

### 12.1 Weight Decay

最常见写法：

```python
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(10, 1)

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    weight_decay=1e-4
)
```

这里的：

```python
weight_decay=1e-4
```

就是 L2/权重衰减。

AdamW 中也常用：

```python
optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-2
)
```

AdamW 推荐用 `weight_decay`，因为它将权重衰减和梯度更新解耦，更符合 weight decay 的原始思想。

---

### 12.2 Dropout

```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)
```

---

### 12.3 手动加 L1 正则化

PyTorch 的优化器没有直接提供 L1 正则化参数，通常手动加入 loss：

```python
lambda_l1 = 1e-5

loss = criterion(outputs, targets)

l1_penalty = 0.0
for param in model.parameters():
    l1_penalty = l1_penalty + param.abs().sum()

loss = loss + lambda_l1 * l1_penalty
```

---

## 13. 正则化强度怎么选？

常见经验：

| 参数 | 常见取值 |
|---|---|
| weight_decay | $10^{-5}$、$10^{-4}$、$10^{-3}$、$10^{-2}$ |
| Dropout p | 0.1、0.2、0.3、0.5 |
| Label smoothing | 0.05、0.1 |
| Early stopping patience | 5、10、20 |

经验上：

| 现象 | 调整方向 |
|---|---|
| 训练集好，验证集差 | 增强正则化 |
| 训练集和验证集都差 | 减弱正则化，或增大模型 |
| loss 下降慢 | 正则化可能太强 |
| 模型不稳定 | 检查学习率、归一化、初始化 |

---

## 14. 正则化和归一化的区别

| 对比项 | 正则化 Regularization | 归一化 Normalization |
|---|---|---|
| 目的 | 减少过拟合，提高泛化 | 稳定输入/激活分布，加速训练 |
| 约束对象 | 模型复杂度、参数、训练过程 | 数据分布、特征尺度、激活分布 |
| 典型方法 | L1、L2、Dropout、Early Stopping | BatchNorm、LayerNorm、数据标准化 |
| 是否直接影响 loss | L1/L2 会直接加到 loss | 通常不直接加到 loss |
| 核心问题 | 泛化能力 | 训练稳定性 |

简单记：

> 正则化主要防止模型“记太死”；归一化主要让模型“学得稳”。

---

## 15. 面试常见问题

### Q1：什么是正则化？

正则化是一类用于抑制过拟合的方法。它通过限制模型复杂度、约束参数大小、随机扰动训练过程或提前停止训练，使模型在未见数据上表现更好。

---

### Q2：L1 和 L2 有什么区别？

L1 正则化使用参数绝对值之和作为惩罚项，容易产生稀疏解；L2 正则化使用参数平方和作为惩罚项，会让权重整体变小但不容易变成 0。深度学习中更常用 L2 或 weight decay。

---

### Q3：Weight Decay 和 L2 正则化一样吗？

在普通 SGD 中，L2 正则化和 weight decay 的更新形式基本等价。

但在 Adam 这类自适应优化器中，直接把 L2 加进梯度和真正的 weight decay 不完全一样。

AdamW 使用的是解耦式 weight decay，因此通常比 Adam + L2 更合理。

---

### Q4：Dropout 为什么能防止过拟合？

Dropout 在训练时随机关闭一部分神经元，使模型不能依赖某几个固定特征，被迫学习更分散、更鲁棒的表示。它类似于训练多个子网络并进行集成，因此可以提升泛化能力。

---

### Q5：正则化越强越好吗？

不是。

正则化太弱会过拟合；正则化太强会欠拟合。

正则化的目标是在训练误差和泛化能力之间取得平衡。

---

## 16. 一页速记版

| 记忆点 | 说明 |
|---|---|
| 正则化目标 | 防止过拟合，提高泛化能力 |
| 数学形式 | $\mathcal{L}_{total}=\mathcal{L}_{data}+\lambda\Omega(\theta)$ |
| L1 | 让参数稀疏，适合特征选择 |
| L2 | 限制权重过大，深度学习常用 |
| Weight Decay | 参数更新时让权重衰减 |
| Dropout | 随机关闭神经元，减少依赖 |
| Early Stopping | 验证集不再变好时停止训练 |
| 数据增强 | 扩大数据分布，减少记忆训练集 |
| Label Smoothing | 降低模型过度自信 |
| 正则化太弱 | 容易过拟合 |
| 正则化太强 | 容易欠拟合 |

---

## 总结

正则化的本质，是用一定的约束或噪声，换取模型更好的泛化能力。

