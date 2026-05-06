# SGD 随机梯度下降详细解析

> 从公式推导、底层数学表示到 PyTorch 实现。  
> 学习目标：理解 SGD 的优化目标、mini-batch 梯度估计、参数更新公式、反向传播关系、Momentum 和 Weight Decay 等工程常用变体。

---

## 目录

1. [SGD 要解决什么问题](#一sgd-要解决什么问题)
2. [从普通梯度下降 GD 开始](#二从普通梯度下降-gd-开始)
3. [SGD 与 GD 的区别](#三sgd-与-gd-的区别)
4. [严格意义上的 SGD：单样本更新](#四严格意义上的-sgd单样本更新)
5. [实际深度学习中常用的 Mini-batch SGD](#五实际深度学习中常用的-mini-batch-sgd)
6. [SGD 随机性的数学基础](#六sgd-随机性的数学基础)
7. [一维与多维参数视角](#七一维与多维参数视角)
8. [以线性回归为例推导 SGD](#八以线性回归为例推导-sgd)
9. [Mini-batch 线性回归的矩阵形式](#九mini-batch-线性回归的矩阵形式)
10. [SGD 在神经网络中的底层数学表示](#十sgd-在神经网络中的底层数学表示)
11. [SGD 与反向传播的关系](#十一sgd-与反向传播的关系)
12. [学习率、Batch Size 与训练稳定性](#十二学习率batch-size-与训练稳定性)
13. [Momentum 与 Weight Decay](#十三momentum-与-weight-decay)
14. [PyTorch 中的 SGD 实现](#十四pytorch-中的-sgd-实现)
15. [SGD 与 Adam 的区别](#十五sgd-与-adam-的区别)
16. [完整训练流程](#十六完整训练流程)
17. [面试回答模板](#十七面试回答模板)
18. [一页速记版](#十八一页速记版)

---

# 一、SGD 要解决什么问题？

深度学习训练的本质是：找到一组参数，使模型预测结果尽可能接近真实标签。SGD 是一种用于最小化损失函数的优化方法。

假设神经网络参数为：

$$
\theta
$$

这里的 $\theta$ 可以表示所有可训练参数，包括：

$$
\theta = \{W_1, b_1, W_2, b_2, \cdots, W_L, b_L\}
$$

其中：

- $W_l$：第 $l$ 层权重矩阵；
- $b_l$：第 $l$ 层偏置；
- $L$：网络层数。

训练目标可以写成最优化问题：

$$
\theta^* = \arg\min_{\theta} J(\theta)
$$

其中：

- $\theta^*$：最优参数；
- $J(\theta)$：损失函数，也叫目标函数或经验风险函数。

SGD 的作用就是不断更新 $\theta$，让 $J(\theta)$ 逐渐变小。

---

# 二、从普通梯度下降 GD 开始

## 1. 数据集表示

假设训练集为：

$$
\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}
$$

其中：

- $N$：样本数量；
- $x_i$：第 $i$ 个输入样本；
- $y_i$：第 $i$ 个真实标签。

模型预测为：

$$
\hat{y}_i = f(x_i; \theta)
$$

单个样本损失为：

$$
\ell(f(x_i;\theta), y_i)
$$

整个训练集上的平均损失为：

$$
J(\theta) = \frac{1}{N}\sum_{i=1}^{N}\ell(f(x_i;\theta), y_i)
$$

## 2. 全量梯度下降更新公式

普通梯度下降使用全部训练样本计算梯度：

$$
\nabla_{\theta}J(\theta)
=
\frac{1}{N}\sum_{i=1}^{N}
\nabla_{\theta}\ell(f(x_i;\theta), y_i)
$$

更新公式为：

$$
\theta_{t+1} = \theta_t - \eta \nabla_{\theta}J(\theta_t)
$$

其中：

- $t$：第 $t$ 次更新；
- $\theta_t$：当前参数；
- $\theta_{t+1}$：更新后的参数；
- $\eta$：学习率；
- $\nabla_{\theta}J(\theta_t)$：损失函数对参数的梯度。

## 3. 为什么是减去梯度？

梯度方向是函数上升最快的方向。也就是说，$\nabla_{\theta}J(\theta)$ 指向让损失增长最快的方向。

我们要最小化损失，所以需要沿相反方向移动：

$$
-\nabla_{\theta}J(\theta)
$$

因此参数更新为：

$$
\theta_{t+1} = \theta_t - \eta \nabla_{\theta}J(\theta_t)
$$

学习率 $\eta$ 控制每一步走多远。

---

# 三、SGD 与 GD 的区别

普通 GD 每次更新都使用全部训练样本，因此梯度稳定，但计算代价高。

SGD 的核心思想是：不使用全部样本，而是随机抽取一个样本或一小批样本来估计整体梯度。

| 方法 | 每次使用数据 | 更新特点 | 主要问题 |
|---|---:|---|---|
| Batch Gradient Descent | 全部 $N$ 个样本 | 梯度方向稳定 | 大数据下计算慢 |
| SGD | 1 个样本 | 更新频率高，噪声大 | 训练曲线震荡明显 |
| Mini-batch SGD | $B$ 个样本 | 效率和稳定性折中 | 需要调学习率和 batch size |

现代深度学习中说的 SGD，通常默认指 **Mini-batch SGD**。

---

# 四、严格意义上的 SGD：单样本更新

随机抽取一个样本：

$$
(x_i, y_i)
$$

单样本损失为：

$$
J_i(\theta) = \ell(f(x_i;\theta), y_i)
$$

SGD 更新公式为：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\nabla_{\theta}
\ell(f(x_i;\theta_t), y_i)
$$

记：

$$
g_t = \nabla_{\theta}\ell(f(x_i;\theta_t), y_i)
$$

则：

$$
\theta_{t+1} = \theta_t - \eta g_t
$$

这里的 $g_t$ 是当前随机样本给出的梯度估计。

> 理解：单样本 SGD 用一个随机样本的梯度 $g_t$ 作为全量梯度的估计。这个估计有噪声，但计算非常快。

---

# 五、实际深度学习中常用的 Mini-batch SGD

实际训练中，很少每次只用一个样本，通常使用一个 mini-batch。

假设第 $t$ 次迭代随机抽到一个 mini-batch：

$$
\mathcal{B}_t \subset \{1,2,\cdots,N\}
$$

batch size 为：

$$
|\mathcal{B}_t| = B
$$

mini-batch 损失为：

$$
J_{\mathcal{B}_t}(\theta)
=
\frac{1}{B}
\sum_{i\in \mathcal{B}_t}
\ell(f(x_i;\theta), y_i)
$$

mini-batch 梯度为：

$$
g_t
=
\nabla_{\theta}J_{\mathcal{B}_t}(\theta_t)
=
\frac{1}{B}
\sum_{i\in \mathcal{B}_t}
\nabla_{\theta}
\ell(f(x_i;\theta_t), y_i)
$$

参数更新为：

$$
\theta_{t+1}
=
\theta_t
-
\eta g_t
$$

也就是：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{1}{B}
\sum_{i\in \mathcal{B}_t}
\nabla_{\theta}
\ell(f(x_i;\theta_t), y_i)
$$

---

# 六、SGD 随机性的数学基础

全量梯度为：

$$
\nabla_{\theta}J(\theta)
=
\frac{1}{N}
\sum_{i=1}^{N}
\nabla_{\theta}\ell_i(\theta)
$$

mini-batch 梯度为：

$$
g_t
=
\frac{1}{B}
\sum_{i\in \mathcal{B}_t}
\nabla_{\theta}\ell_i(\theta_t)
$$

如果 mini-batch 是均匀随机采样的，那么：

$$
\mathbb{E}[g_t]
=
\nabla_{\theta}J(\theta_t)
$$

这表示：mini-batch 梯度虽然有噪声，但它是全量梯度的无偏估计。

也可以写成：

$$
g_t = \nabla J(\theta_t) + \epsilon_t
$$

其中 $\epsilon_t$ 表示随机采样带来的梯度噪声。

这种噪声会导致训练曲线波动，但也可能帮助模型跳出较差局部区域或鞍点。SGD 的泛化能力常常与这种随机噪声有关。

---

# 七、一维与多维参数视角

## 1. 一维参数

假设只有一个参数 $w$，损失函数为 $J(w)$。

更新公式为：

$$
w_{t+1}
=
w_t
-
\eta
\frac{dJ(w_t)}{dw}
$$

如果：

$$
\frac{dJ(w_t)}{dw} > 0
$$

说明 $J(w)$ 随着 $w$ 增大而增大，所以应该减小 $w$。

如果：

$$
\frac{dJ(w_t)}{dw} < 0
$$

说明 $J(w)$ 随着 $w$ 增大而减小，所以应该增大 $w$。

因此，$w \leftarrow w - \eta \frac{dJ}{dw}$ 的本质是沿损失下降方向移动参数。

## 2. 多维参数

如果参数是向量：

$$
\theta =
\begin{bmatrix}
\theta_1 \\
\theta_2 \\
\vdots \\
\theta_d
\end{bmatrix}
$$

损失函数为：

$$
J(\theta_1,\theta_2,\cdots,\theta_d)
$$

梯度为：

$$
\nabla_{\theta}J(\theta)
=
\begin{bmatrix}
\frac{\partial J}{\partial \theta_1} \\
\frac{\partial J}{\partial \theta_2} \\
\vdots \\
\frac{\partial J}{\partial \theta_d}
\end{bmatrix}
$$

每个参数分别更新：

$$
\theta_{j,t+1}
=
\theta_{j,t}
-
\eta
\frac{\partial J}{\partial \theta_j}
$$

其中：

$$
j = 1,2,\cdots,d
$$

---

# 八、以线性回归为例推导 SGD

假设模型为：

$$
\hat{y}_i = wx_i + b
$$

单样本平方误差损失为：

$$
\ell_i(w,b)
=
\frac{1}{2}
(\hat{y}_i - y_i)^2
$$

代入模型：

$$
\ell_i(w,b)
=
\frac{1}{2}
(wx_i + b - y_i)^2
$$

令误差为：

$$
e_i = \hat{y}_i - y_i = wx_i + b - y_i
$$

则：

$$
\ell_i(w,b) = \frac{1}{2}e_i^2
$$

## 1. 对 $w$ 求偏导

$$
\frac{\partial \ell_i}{\partial w}
=
\frac{\partial}{\partial w}
\frac{1}{2}
(wx_i+b-y_i)^2
$$

使用链式法则：

$$
\frac{\partial \ell_i}{\partial w}
=
(wx_i+b-y_i)x_i
$$

也就是：

$$
\frac{\partial \ell_i}{\partial w}
=
e_i x_i
$$

## 2. 对 $b$ 求偏导

$$
\frac{\partial \ell_i}{\partial b}
=
\frac{\partial}{\partial b}
\frac{1}{2}
(wx_i+b-y_i)^2
$$

因为：

$$
\frac{\partial(wx_i+b-y_i)}{\partial b}=1
$$

所以：

$$
\frac{\partial \ell_i}{\partial b}
=
wx_i+b-y_i
=
e_i
$$

## 3. 单样本 SGD 更新

$$
w_{t+1}
=
w_t
-
\eta e_i x_i
$$

$$
b_{t+1}
=
b_t
-
\eta e_i
$$

其中：

$$
e_i = wx_i + b - y_i
$$

---

# 九、Mini-batch 线性回归的矩阵形式

假设一个 batch 的输入矩阵为：

$$
X \in \mathbb{R}^{B\times d}
$$

权重为：

$$
w \in \mathbb{R}^{d\times 1}
$$

偏置为：

$$
b \in \mathbb{R}
$$

真实标签为：

$$
y \in \mathbb{R}^{B\times 1}
$$

预测为：

$$
\hat{y} = Xw + b
$$

这里的 $b$ 会广播到每个样本：

$$
\hat{y} = Xw + b\mathbf{1}
$$

其中：

$$
\mathbf{1}\in\mathbb{R}^{B\times 1}
$$

误差向量为：

$$
e = \hat{y} - y = Xw + b\mathbf{1} - y
$$

mini-batch MSE 损失为：

$$
J_{\mathcal{B}}(w,b)
=
\frac{1}{2B}
\|Xw+b\mathbf{1}-y\|_2^2
$$

也就是：

$$
J_{\mathcal{B}}(w,b)
=
\frac{1}{2B}e^T e
$$

对 $w$ 求梯度：

$$
\nabla_w J_{\mathcal{B}}
=
\frac{1}{B}X^T e
$$

对 $b$ 求梯度：

$$
\nabla_b J_{\mathcal{B}}
=
\frac{1}{B}\mathbf{1}^T e
$$

因此更新公式为：

$$
w_{t+1}
=
w_t
-
\eta
\frac{1}{B}X^T e
$$

$$
b_{t+1}
=
b_t
-
\eta
\frac{1}{B}
\mathbf{1}^T e
$$

---

# 十、SGD 在神经网络中的底层数学表示

以一个两层神经网络为例：

$$
z_1 = XW_1 + b_1
$$

$$
a_1 = \phi(z_1)
$$

$$
z_2 = a_1W_2 + b_2
$$

$$
\hat{y} = z_2
$$

其中：

- $X$：输入 batch；
- $W_1, b_1$：第一层参数；
- $\phi$：激活函数；
- $a_1$：隐藏层激活输出；
- $W_2, b_2$：第二层参数；
- $\hat{y}$：模型输出。

损失函数为：

$$
J(\theta)
=
\frac{1}{B}
\sum_{i=1}^{B}
\ell(\hat{y}_i,y_i)
$$

所有参数集合为：

$$
\theta = \{W_1,b_1,W_2,b_2\}
$$

SGD 对每个参数分别更新：

$$
W_1 \leftarrow W_1 - \eta \frac{\partial J}{\partial W_1}
$$

$$
b_1 \leftarrow b_1 - \eta \frac{\partial J}{\partial b_1}
$$

$$
W_2 \leftarrow W_2 - \eta \frac{\partial J}{\partial W_2}
$$

$$
b_2 \leftarrow b_2 - \eta \frac{\partial J}{\partial b_2}
$$

更一般地，第 $l$ 层参数更新为：

$$
W_l \leftarrow W_l - \eta \frac{\partial J}{\partial W_l}
$$

$$
b_l \leftarrow b_l - \eta \frac{\partial J}{\partial b_l}
$$

> 与激活函数的关系：激活函数影响反向传播得到的梯度，而 SGD 使用这些梯度更新参数。激活函数负责表达与梯度传播，优化器负责利用梯度移动参数。

---

# 十一、SGD 与反向传播的关系

SGD 本身不负责求梯度。

SGD 只负责：

$$
\text{参数} = \text{参数} - \eta \times \text{梯度}
$$

梯度来自反向传播。

完整训练过程是：

$$
\text{前向传播}
\rightarrow
\text{计算损失}
\rightarrow
\text{反向传播求梯度}
\rightarrow
\text{SGD 更新参数}
$$

对应到 PyTorch：

```python
pred = model(x)           # 前向传播
loss = criterion(pred, y) # 计算损失
loss.backward()           # 反向传播，计算梯度
optimizer.step()          # SGD 根据梯度更新参数
optimizer.zero_grad()     # 清空梯度
```

其中：

- `loss.backward()` 计算 $\frac{\partial J}{\partial \theta}$；
- `optimizer.step()` 执行 $\theta \leftarrow \theta - \eta \nabla_\theta J$；
- `optimizer.zero_grad()` 清空历史梯度。

## 为什么要清空梯度？

在 PyTorch 中，梯度默认会累加。

第一次反向传播得到：

$$
g_1 = \nabla_{\theta}J_1(\theta)
$$

第二次反向传播得到：

$$
g_2 = \nabla_{\theta}J_2(\theta)
$$

如果不清空梯度，参数的 `.grad` 会变成：

$$
g_1 + g_2
$$

而不是单独的 $g_2$。

常见写法是：

```python
for x, y in dataloader:
    optimizer.zero_grad()
    pred = model(x)
    loss = criterion(pred, y)
    loss.backward()
    optimizer.step()
```

---

# 十二、学习率、Batch Size 与训练稳定性

## 1. 学习率 $\eta$

SGD 更新公式：

$$
\theta_{t+1}
=
\theta_t
-
\eta g_t
$$

| 学习率情况 | 参数变化 | 训练表现 |
|---|---|---|
| $\eta$ 太小 | 每步更新很小 | 收敛慢，训练时间长 |
| $\eta$ 合适 | 逐步靠近较优区域 | loss 稳定下降 |
| $\eta$ 太大 | 步长过大，可能跨过最优区域 | 震荡、发散，甚至 NaN |

## 2. Batch Size

mini-batch 梯度为：

$$
g_t
=
\frac{1}{B}
\sum_{i\in \mathcal{B}_t}
\nabla_{\theta}\ell_i(\theta_t)
$$

| Batch Size | 优点 | 缺点 |
|---|---|---|
| 小 batch | 更新频率高，显存占用低，噪声可能提升泛化 | loss 波动大，硬件利用率可能较低 |
| 大 batch | 梯度更稳定，硬件并行效率高 | 显存占用大，更新次数少，可能需要调整学习率 |

---

# 十三、Momentum 与 Weight Decay

## 1. SGD with Momentum

普通 SGD 只看当前梯度：

$$
\theta_{t+1}
=
\theta_t
-
\eta g_t
$$

Momentum 会引入历史梯度方向。

定义速度变量：

$$
v_t
$$

更新公式为：

$$
v_t
=
\mu v_{t-1}
+
g_t
$$

$$
\theta_{t+1}
=
\theta_t
-
\eta v_t
$$

其中：

- $v_t$：动量累积方向；
- $\mu$：动量系数，常用 $0.9$；
- $g_t$：当前 mini-batch 梯度。

也有另一种等价风格：

$$
v_t
=
\mu v_{t-1}
-
\eta g_t
$$

$$
\theta_{t+1}
=
\theta_t
+
v_t
$$

直观理解：Momentum 像小球在损失曲面上滚动，会保留过去的运动方向，从而减少震荡、加速一致方向上的收敛。

## 2. SGD with Weight Decay

Weight Decay 是一种常用正则化方式。

原始损失为：

$$
J(\theta)
$$

加入 L2 正则后：

$$
J_{\text{reg}}(\theta)
=
J(\theta)
+
\frac{\lambda}{2}
\|\theta\|_2^2
$$

对参数求梯度：

$$
\nabla_{\theta}J_{\text{reg}}(\theta)
=
\nabla_{\theta}J(\theta)
+
\lambda \theta
$$

SGD 更新为：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\left(
\nabla_{\theta}J(\theta_t)
+
\lambda\theta_t
\right)
$$

展开：

$$
\theta_{t+1}
=
(1-\eta\lambda)\theta_t
-
\eta
\nabla_{\theta}J(\theta_t)
$$

可以看到，Weight Decay 会让参数每次更新时被轻微缩小：

$$
\theta_t \rightarrow (1-\eta\lambda)\theta_t
$$

这可以抑制参数过大，降低过拟合风险。

---

# 十四、PyTorch 中的 SGD 实现

## 1. 基础 SGD

```python
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(10, 1)
criterion = nn.MSELoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01
)

x = torch.randn(32, 10)
y = torch.randn(32, 1)

optimizer.zero_grad()
pred = model(x)
loss = criterion(pred, y)
loss.backward()
optimizer.step()
```

## 2. 使用 Momentum

```python
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9
)
```

数学上对应：

$$
v_t = \mu v_{t-1} + g_t
$$

$$
\theta_{t+1} = \theta_t - \eta v_t
$$

## 3. 使用 Weight Decay

```python
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    weight_decay=1e-4
)
```

数学上近似对应：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\left(g_t + \lambda\theta_t\right)
$$

## 4. 同时使用 Momentum 和 Weight Decay

```python
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=1e-4
)
```

## 5. 手写 SGD 示例

下面不用 PyTorch 优化器，手写线性回归的 SGD 更新：

```python
import torch

torch.manual_seed(0)

# 数据：y = 3x + 2 + noise
x = torch.randn(100, 1)
y = 3 * x + 2 + 0.1 * torch.randn(100, 1)

w = torch.randn(1, 1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

lr = 0.01
batch_size = 16
epochs = 20

for epoch in range(epochs):
    perm = torch.randperm(x.shape[0])
    x_shuffled = x[perm]
    y_shuffled = y[perm]

    for start in range(0, x.shape[0], batch_size):
        end = start + batch_size

        xb = x_shuffled[start:end]
        yb = y_shuffled[start:end]

        pred = xb @ w + b
        loss = ((pred - yb) ** 2).mean()
        loss.backward()

        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad

            w.grad.zero_()
            b.grad.zero_()

    if (epoch + 1) % 5 == 0:
        print(f"epoch={epoch+1}, loss={loss.item():.4f}, w={w.item():.4f}, b={b.item():.4f}")
```

核心更新是：

```python
w -= lr * w.grad
b -= lr * b.grad
```

对应数学公式：

$$
w \leftarrow w - \eta \frac{\partial J}{\partial w}
$$

$$
b \leftarrow b - \eta \frac{\partial J}{\partial b}
$$

---

# 十五、SGD 与 Adam 的区别

SGD 更新：

$$
\theta_{t+1}
=
\theta_t
-
\eta g_t
$$

Adam 会同时维护一阶矩和二阶矩：

$$
m_t
=
\beta_1 m_{t-1}
+
(1-\beta_1)g_t
$$

$$
v_t
=
\beta_2 v_{t-1}
+
(1-\beta_2)g_t^2
$$

然后根据梯度均值和平方均值自适应调整每个参数的步长。

| 优化器 | 特点 | 常见场景 |
|---|---|---|
| SGD | 简单、稳定、泛化常较好，但调参要求高 | CNN、传统视觉任务、大规模训练 |
| SGD + Momentum | 加速收敛，减少震荡 | ResNet、CNN 常用 |
| Adam | 自适应学习率，收敛快，调参相对容易 | Transformer、NLP、推荐、快速实验 |
| AdamW | Adam + 解耦权重衰减 | Transformer、大模型常用 |

---

# 十六、完整训练流程

假设训练 $E$ 个 epoch。

第 $e$ 个 epoch：

$$
e = 1,2,\cdots,E
$$

每个 epoch 随机打乱数据：

$$
\mathcal{D}_{\text{shuffle}}
$$

然后划分 mini-batch：

$$
\mathcal{B}_1,\mathcal{B}_2,\cdots,\mathcal{B}_T
$$

其中：

$$
T \approx \frac{N}{B}
$$

对每个 mini-batch 执行：

$$
\hat{y}_{\mathcal{B}_t}
=
f(X_{\mathcal{B}_t};\theta_t)
$$

$$
J_{\mathcal{B}_t}(\theta_t)
=
\frac{1}{B}
\sum_{i\in \mathcal{B}_t}
\ell(\hat{y}_i,y_i)
$$

$$
g_t
=
\nabla_{\theta}
J_{\mathcal{B}_t}(\theta_t)
$$

$$
\theta_{t+1}
=
\theta_t
-
\eta g_t
$$

流程总结：

1. 每个 epoch 开始时通常打乱训练数据；
2. 将数据划分为多个 mini-batch；
3. 对每个 mini-batch 执行前向传播；
4. 计算损失；
5. 通过反向传播计算梯度；
6. 使用 SGD 更新参数；
7. 重复多个 epoch，直到模型收敛。

---

# 十七、面试回答模板

> SGD 是随机梯度下降，用于最小化神经网络的损失函数。普通梯度下降每次用全部训练集计算梯度，而 SGD 每次随机使用一个样本或一个 mini-batch 来估计整体梯度。它的核心更新公式是 $\theta_{t+1}=\theta_t-\eta g_t$，其中 $g_t$ 是当前 mini-batch 上损失对参数的梯度。由于 mini-batch 梯度是全量梯度的随机估计，所以 SGD 计算效率高，并且具有一定噪声；这种噪声可能帮助模型跳出鞍点或较差局部区域。但它也会导致训练过程震荡，因此常配合 momentum、学习率衰减和 weight decay 使用。

---

# 十八、一页速记版

| 记忆点 | 公式 / 说明 |
|---|---|
| 优化目标 | $\theta^*=\arg\min_\theta J(\theta)$ |
| 全量损失 | $J(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell(f(x_i;\theta),y_i)$ |
| mini-batch 损失 | $J_{\mathcal{B}}(\theta)=\frac{1}{B}\sum_{i\in\mathcal{B}}\ell(f(x_i;\theta),y_i)$ |
| mini-batch 梯度 | $g_t=\nabla_\theta J_{\mathcal{B}_t}(\theta_t)$ |
| SGD 更新 | $\theta_{t+1}=\theta_t-\eta g_t$ |
| Momentum | $v_t=\mu v_{t-1}+g_t$；$\theta_{t+1}=\theta_t-\eta v_t$ |
| Weight Decay | $\theta_{t+1}=\theta_t-\eta(g_t+\lambda\theta_t)$ |
| 核心一句话 | 用随机 mini-batch 估计全量梯度，然后让参数沿损失下降方向走一小步。 |

---

## 后续可扩展方向

建议后续继续学习：

- Momentum
- Nesterov Momentum
- AdaGrad
- RMSProp
- Adam
- AdamW
- 学习率调度器
- 权重衰减与正则化的区别

