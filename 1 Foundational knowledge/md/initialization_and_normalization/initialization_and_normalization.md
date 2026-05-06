# 深度学习中的初始化和归一化

初始化和归一化与激活函数、梯度消失、梯度爆炸、dead ReLU 都属于同一条主线：**让深层网络更稳定、更容易训练**。

---

## 一、为什么需要初始化和归一化

神经网络一层通常可以写成：

$$
z^{(l)} = W^{(l)}a^{(l-1)} + b^{(l)}
$$

$$
a^{(l)} = f(z^{(l)})
$$

其中：

- $W^{(l)}$：第 $l$ 层权重
- $b^{(l)}$：偏置
- $z^{(l)}$：线性输出
- $f$：激活函数
- $a^{(l)}$：激活后的输出

深层网络训练困难，核心原因通常来自两类问题：

### 1. 前向传播不稳定

如果每一层输出的方差不断变大：

$$
\operatorname{Var}(a^{(l)}) \rightarrow \infty
$$

那么后面层的输入会越来越大，激活函数可能进入饱和区，或者导致数值爆炸。

如果每一层输出的方差不断变小：

$$
\operatorname{Var}(a^{(l)}) \rightarrow 0
$$

那么信息会逐层衰减，后面的层几乎接收不到有效信号。

### 2. 反向传播不稳定

反向传播本质上是链式法则：

$$
\frac{\partial L}{\partial W^{(l)}} 
=
\frac{\partial L}{\partial a^{(L)}}
\frac{\partial a^{(L)}}{\partial a^{(L-1)}}
\cdots
\frac{\partial a^{(l)}}{\partial W^{(l)}}
$$

如果每一层的梯度因子都偏小，就会出现：

$$
\|\nabla\| \rightarrow 0
$$

这就是**梯度消失**。

如果每一层的梯度因子都偏大，就会出现：

$$
\|\nabla\| \rightarrow \infty
$$

这就是**梯度爆炸**。

所以初始化和归一化的共同目标是：

$$
\text{让前向信号和反向梯度在层与层之间保持稳定}
$$

---

## 二、参数初始化

### 1. 什么是参数初始化

参数初始化就是在训练开始前，给网络权重 $W$ 和偏置 $b$ 赋初始值。

一般来说：

$$
W \sim \text{某种分布}
$$

$$
b = 0 \quad \text{或一个较小常数}
$$

初始化看起来只是训练前的一步，但它会直接影响：

- 模型是否能开始有效学习
- 梯度是否稳定
- 激活值是否合理
- 是否容易出现 dead ReLU
- 收敛速度快慢

---

## 三、为什么不能全部初始化为 0

假设某一层有多个神经元，如果所有权重都初始化为 0：

$$
W_1 = W_2 = W_3 = \cdots = 0
$$

那么每个神经元接收到的输入一样，输出也一样。

反向传播时，每个神经元得到的梯度也一样：

$$
\frac{\partial L}{\partial W_1}
=
\frac{\partial L}{\partial W_2}
=
\frac{\partial L}{\partial W_3}
$$

于是它们会始终保持相同更新。

这叫做**对称性问题**。

也就是说，多个神经元虽然数量很多，但学到的是同一种特征，等价于只有一个神经元。

所以权重不能全部初始化为 0。

不过偏置通常可以初始化为 0：

$$
b = 0
$$

因为只要权重是随机的，不同神经元仍然可以打破对称性。

---

## 四、随机初始化的问题

最简单的做法是：

$$
W \sim \mathcal{N}(0, 1)
$$

也就是从标准正态分布采样。

但这通常不合适。

假设：

$$
z = \sum_{i=1}^{n} w_i x_i
$$

如果 $w_i$ 和 $x_i$ 相互独立，且均值为 0，那么：

$$
\operatorname{Var}(z)
=
\sum_{i=1}^{n} \operatorname{Var}(w_i x_i)
$$

近似有：

$$
\operatorname{Var}(z)
=
n \operatorname{Var}(w)\operatorname{Var}(x)
$$

如果：

$$
\operatorname{Var}(w)=1
$$

那么：

$$
\operatorname{Var}(z)=n\operatorname{Var}(x)
$$

当输入维度 $n$ 很大时，输出方差会被放大很多倍。

所以权重方差不能随便设，应该和输入维度有关。

---

## 五、Xavier 初始化

Xavier 初始化也叫 Glorot 初始化，主要适合：

- Sigmoid
- Tanh
- 线性激活
- 前后层希望方差保持稳定的网络

它的核心思想是：

$$
\operatorname{Var}(W) = \frac{2}{n_{in}+n_{out}}
$$

其中：

- $n_{in}$：输入维度，也叫 fan-in
- $n_{out}$：输出维度，也叫 fan-out

如果使用均匀分布：

$$
W \sim U\left(-\sqrt{\frac{6}{n_{in}+n_{out}}}, \sqrt{\frac{6}{n_{in}+n_{out}}}\right)
$$

如果使用正态分布：

$$
W \sim \mathcal{N}\left(0, \frac{2}{n_{in}+n_{out}}\right)
$$

Xavier 初始化希望同时兼顾：

$$
\operatorname{Var}(a^{(l)}) \approx \operatorname{Var}(a^{(l-1)})
$$

以及：

$$
\operatorname{Var}(\nabla^{(l)}) \approx \operatorname{Var}(\nabla^{(l+1)})
$$

简单说就是：

> 前向传播别爆炸，反向传播也别爆炸。

---

## 六、Kaiming 初始化

Kaiming 初始化也叫 He 初始化，主要适合：

- ReLU
- Leaky ReLU
- PReLU

因为 ReLU 会把负半轴置为 0：

$$
\operatorname{ReLU}(x)=\max(0,x)
$$

如果输入大致对称分布，那么大约一半输入会被置为 0。

这会让激活值方差大约减半。

为了抵消这个影响，Kaiming 初始化设置：

$$
\operatorname{Var}(W)=\frac{2}{n_{in}}
$$

如果使用正态分布：

$$
W \sim \mathcal{N}\left(0, \frac{2}{n_{in}}\right)
$$

对应标准差为：

$$
\operatorname{Std}(W)=\sqrt{\frac{2}{n_{in}}}
$$

如果使用均匀分布，常见形式为：

$$
W \sim U\left(-\sqrt{\frac{6}{n_{in}}}, \sqrt{\frac{6}{n_{in}}}\right)
$$

核心思想是：

> ReLU 会丢掉一半信号，所以初始化时把权重方差适当放大。

---

## 七、初始化怎么选

| 网络/激活函数 | 推荐初始化 | 原因 |
|---|---|---|
| Sigmoid | Xavier | 尽量保持前后层方差稳定 |
| Tanh | Xavier | Tanh 零中心，适合 Xavier |
| ReLU | Kaiming | ReLU 会截断负半轴 |
| Leaky ReLU | Kaiming | 负半轴保留小斜率，但仍类似 ReLU |
| PReLU | Kaiming | 和 ReLU 家族匹配 |
| GELU / SiLU | Xavier 或 Kaiming 都常见 | 工程中依赖具体架构，Transformer 多配合 LayerNorm |
| Transformer | 通常使用框架默认初始化 + LayerNorm | 归一化和残差更关键 |

---

## 八、PyTorch 中的初始化

PyTorch 常用初始化函数在：

```python
torch.nn.init
```

### 1. Xavier 初始化

```python
import torch
import torch.nn as nn

linear = nn.Linear(128, 64)

nn.init.xavier_uniform_(linear.weight)
nn.init.zeros_(linear.bias)
```

正态版本：

```python
nn.init.xavier_normal_(linear.weight)
```

### 2. Kaiming 初始化

适合 ReLU：

```python
linear = nn.Linear(128, 64)

nn.init.kaiming_normal_(linear.weight, nonlinearity='relu')
nn.init.zeros_(linear.bias)
```

均匀版本：

```python
nn.init.kaiming_uniform_(linear.weight, nonlinearity='relu')
```

Leaky ReLU：

```python
nn.init.kaiming_normal_(
    linear.weight,
    a=0.01,
    nonlinearity='leaky_relu'
)
```

---

## 九、归一化

### 1. 什么是归一化

归一化是指对神经网络中的数据或中间激活进行标准化处理，让它们具有更稳定的分布。

常见目标是让数据接近：

$$
\mu = 0
$$

$$
\sigma = 1
$$

即：

$$
\hat{x} = \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

其中：

- $\mu$：均值
- $\sigma^2$：方差
- $\epsilon$：很小的常数，防止除 0

归一化的核心作用是：

> 让每一层看到的输入分布更稳定，从而提升训练稳定性和收敛速度。

---

## 十、Batch Normalization

Batch Normalization，简称 BatchNorm，通常用于 CNN、MLP。

它对一个 batch 内的数据做归一化。

对于一批输入：

$$
B = \{x_1, x_2, ..., x_m\}
$$

计算 batch 均值：

$$
\mu_B = \frac{1}{m}\sum_{i=1}^{m}x_i
$$

计算 batch 方差：

$$
\sigma_B^2 = \frac{1}{m}\sum_{i=1}^{m}(x_i-\mu_B)^2
$$

归一化：

$$
\hat{x}_i = \frac{x_i-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}
$$

然后进行可学习缩放和平移：

$$
y_i = \gamma \hat{x}_i + \beta
$$

其中：

- $\gamma$：可学习缩放参数
- $\beta$：可学习平移参数

为什么还要加 $\gamma$ 和 $\beta$？

因为如果只做标准化，网络表达能力可能受限。

加入 $\gamma$ 和 $\beta$ 后，模型可以自己决定是否保留归一化效果。

极端情况下，如果模型想恢复原始分布，可以通过学习合适的 $\gamma$ 和 $\beta$ 来实现。

---

## 十一、BatchNorm 的训练和推理区别

### 训练阶段

BatchNorm 使用当前 batch 的均值和方差：

$$
\mu_B,\sigma_B^2
$$

### 推理阶段

推理时通常 batch size 可能是 1，也可能数据分布不稳定，所以不能依赖当前 batch。

因此 BatchNorm 使用训练过程中维护的滑动平均：

$$
\mu_{running}
$$

$$
\sigma^2_{running}
$$

所以 PyTorch 中一定要注意：

```python
model.train()
```

用于训练模式。

```python
model.eval()
```

用于推理模式。

如果推理时忘记调用：

```python
model.eval()
```

BatchNorm 和 Dropout 都可能行为异常。

---

## 十二、Layer Normalization

Layer Normalization，简称 LayerNorm，常用于：

- Transformer
- RNN
- 大语言模型
- 小 batch 或 batch size 不稳定的任务

LayerNorm 不依赖 batch 维度，而是对单个样本内部的特征维度做归一化。

对于一个样本的特征：

$$
x = [x_1,x_2,\dots,x_d]
$$

计算：

$$
\mu = \frac{1}{d}\sum_{i=1}^{d}x_i
$$

$$
\sigma^2 = \frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2
$$

归一化：

$$
\hat{x}_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

再做缩放和平移：

$$
y_i = \gamma \hat{x}_i + \beta
$$

BatchNorm 和 LayerNorm 最大区别是：

| 方法 | 归一化维度 | 依赖 batch size 吗 | 常见场景 |
|---|---|---|---|
| BatchNorm | batch 维度 | 依赖 | CNN、MLP |
| LayerNorm | 特征维度 | 不依赖 | Transformer、RNN、LLM |

---

## 十三、为什么 Transformer 常用 LayerNorm

Transformer 中常见结构是：

$$
x + \operatorname{Sublayer}(\operatorname{LayerNorm}(x))
$$

或者：

$$
\operatorname{LayerNorm}(x + \operatorname{Sublayer}(x))
$$

Transformer 不适合强依赖 batch 统计量，原因包括：

1. 序列长度可能变化；
2. batch size 可能受显存限制；
3. NLP 中不同样本长度差异明显；
4. 自注意力结构更适合按 token 或特征归一化；
5. 推理时 batch 情况不稳定。

所以 Transformer、BERT、GPT 这类模型通常使用 LayerNorm，而不是 BatchNorm。

---

## 十四、BatchNorm 和 LayerNorm 的核心区别

假设输入张量形状为：

$$
[B, D]
$$

其中：

- $B$：batch size
- $D$：特征维度

BatchNorm 通常对 batch 维度统计：

$$
\mu_j = \frac{1}{B}\sum_{i=1}^{B}x_{ij}
$$

也就是每个特征在一个 batch 内求均值。

LayerNorm 通常对特征维度统计：

$$
\mu_i = \frac{1}{D}\sum_{j=1}^{D}x_{ij}
$$

也就是每个样本自己内部求均值。

一句话总结：

> BatchNorm 看“同一个特征在不同样本中的分布”，LayerNorm 看“同一个样本内部不同特征的分布”。

---

## 十五、归一化为什么能稳定训练

归一化主要带来几个好处：

### 1. 降低中间层分布漂移

训练过程中，前面层参数不断变化，后面层看到的输入分布也会不断变化。

归一化让中间特征保持相对稳定：

$$
\hat{x} = \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

这样后面层更容易学习。

### 2. 改善梯度传播

当激活值尺度过大或过小时，梯度也容易异常。

归一化可以让激活尺度保持在合理范围内，从而缓解：

- 梯度消失
- 梯度爆炸
- loss 震荡
- NaN

### 3. 允许使用更大学习率

归一化后训练更加稳定，有时可以使用更大的学习率，加快收敛。

### 4. 对初始化不那么敏感

如果没有归一化，初始化稍微不合适就可能训练困难。

有了归一化后，网络对初始化的敏感性会下降。

但这不代表初始化不重要。

---

## 十六、常见归一化方法对比

| 方法 | 归一化对象 | 是否依赖 batch | 常见场景 |
|---|---|---|---|
| BatchNorm | 同一特征在 batch 内 | 是 | CNN、MLP |
| LayerNorm | 单个样本的特征维度 | 否 | Transformer、RNN、LLM |
| InstanceNorm | 单个样本、单个通道内的空间维度 | 否 | 风格迁移、图像生成 |
| GroupNorm | 通道分组后归一化 | 否 | 小 batch 图像任务 |
| RMSNorm | 只使用均方根，不减均值 | 否 | 大语言模型 |
| WeightNorm | 对权重进行重参数化 | 否 | 某些序列模型、生成模型 |
| SpectralNorm | 约束权重谱范数 | 否 | GAN 判别器稳定训练 |

---

## 十七、PyTorch 中的归一化

### 1. BatchNorm1d

适合 MLP 或一维特征：

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(128, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Linear(256, 10)
)
```

### 2. BatchNorm2d

适合 CNN：

```python
model = nn.Sequential(
    nn.Conv2d(3, 64, kernel_size=3, padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Conv2d(64, 128, kernel_size=3, padding=1),
    nn.BatchNorm2d(128),
    nn.ReLU()
)
```

对于 CNN 输入：

$$
[N,C,H,W]
$$

BatchNorm2d 对每个通道 $C$ 分别统计 batch 和空间维度上的均值方差。

### 3. LayerNorm

适合 Transformer 或 MLP：

```python
model = nn.Sequential(
    nn.Linear(128, 256),
    nn.LayerNorm(256),
    nn.GELU(),
    nn.Linear(256, 10)
)
```

Transformer block 中常见：

```python
class SimpleBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        return x + self.ffn(self.norm(x))
```

---

## 十八、初始化和归一化的关系

初始化和归一化不是互相替代，而是互相配合。

### 初始化解决的是训练起点问题

初始化决定训练刚开始时：

$$
W^{(0)}
$$

是什么样的。

它影响第一轮前向传播和反向传播是否稳定。

### 归一化解决的是训练过程问题

归一化在训练过程中持续调整中间激活分布：

$$
x \rightarrow \hat{x}
$$

让网络在参数不断变化时仍然保持稳定。

可以这样理解：

| 技术 | 解决阶段 | 核心作用 |
|---|---|---|
| 初始化 | 训练开始时 | 给网络一个合理起点 |
| 归一化 | 训练过程中 | 持续稳定中间分布 |
| 激活函数 | 每一层非线性变换 | 提供表达能力并影响梯度传播 |
| 残差连接 | 深层网络中 | 改善信息和梯度流动 |

---

## 十九、和激活函数的搭配

| 激活函数 | 推荐初始化 | 常见归一化 |
|---|---|---|
| Sigmoid | Xavier | 较少用于深层隐藏层 |
| Tanh | Xavier | RNN 中可能配合 LayerNorm |
| ReLU | Kaiming | BatchNorm 常见 |
| Leaky ReLU | Kaiming | BatchNorm / GroupNorm |
| GELU | Xavier 或框架默认 | LayerNorm |
| SiLU | Xavier / Kaiming | BatchNorm / LayerNorm |
| Softmax | 通常用于输出层 | 一般不在 Softmax 后做归一化 |

---

## 二十、常见面试问题

### 1. 为什么权重不能全部初始化为 0？

因为会导致神经元对称性问题。所有神经元输出相同、梯度相同、更新相同，最终学不到不同特征。

### 2. Xavier 初始化适合什么激活函数？

主要适合 Tanh、Sigmoid、线性激活等较对称的激活函数。

它的核心公式是：

$$
\operatorname{Var}(W)=\frac{2}{n_{in}+n_{out}}
$$

### 3. Kaiming 初始化为什么适合 ReLU？

因为 ReLU 会把负半轴置为 0，大约丢失一半激活信号。

Kaiming 初始化使用：

$$
\operatorname{Var}(W)=\frac{2}{n_{in}}
$$

来补偿 ReLU 带来的方差衰减。

### 4. BatchNorm 和 LayerNorm 有什么区别？

BatchNorm 依赖 batch 统计量，常用于 CNN。

LayerNorm 不依赖 batch，按单个样本的特征维度归一化，常用于 Transformer。

### 5. 为什么 BatchNorm 推理时要用 running mean 和 running var？

因为推理时 batch size 可能很小，甚至为 1，当前 batch 的均值方差不稳定。

所以推理时使用训练阶段累计的滑动均值和方差。

### 6. 为什么归一化后还需要 $\gamma$ 和 $\beta$？

因为单纯标准化会限制表达能力。

加入：

$$
y = \gamma \hat{x}+\beta
$$

后，模型可以学习合适的缩放和平移，必要时甚至恢复原始分布。

---

## 二十一、一句话总结

**初始化**决定网络训练一开始信号和梯度是否稳定；**归一化**在训练过程中持续稳定中间特征分布。

二者共同作用于深层网络的核心问题：

$$
\text{防止激活值和梯度在层间传播时爆炸或消失}
$$

更简洁地说：

> 初始化给网络一个好的起点，归一化让网络在训练过程中不容易跑偏。

