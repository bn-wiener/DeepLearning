# Momentum 优化器详细解析

公式推导 · 底层数学表示 · PyTorch 实现

本文系统整理 **Momentum（动量法）优化器**，从普通 SGD 的局限出发，逐步推导 Momentum 的核心公式、指数加权历史梯度、减少震荡与加速收敛的数学原因，并补充 Nesterov Momentum、PyTorch 使用方式和手写简化版实现。

---

## 一、Momentum 解决什么问题？

普通梯度下降或 SGD 的更新方式是：

$$
\theta_{t+1}=\theta_t-\eta \nabla_\theta J(\theta_t)
$$

其中：

| 符号 | 含义 |
|---|---|
| $\theta_t$ | 第 $t$ 步的模型参数 |
| $J(\theta)$ | 损失函数 |
| $\nabla_\theta J(\theta_t)$ | 当前参数处的梯度 |
| $\eta$ | 学习率 |

SGD 的问题是：**它只看当前这一步的梯度，没有记忆过去的更新方向。**

这会导致两个典型问题：

1. **在峡谷型 loss surface 中来回震荡**
2. **在真正下降方向上前进很慢**

例如损失函数地形像一个狭长山谷：

- 横向方向梯度大，容易左右震荡；
- 纵向方向梯度小，下降速度慢。

Momentum 的核心思想是：

> 不只看当前梯度，还要保留过去梯度方向的“惯性”，让参数更新更稳定、更快。

---

## 二、SGD 的底层数学形式

假设训练集为：

$$
\mathcal{D}=\{(x_i,y_i)\}_{i=1}^{N}
$$

单个样本损失为：

$$
\ell(f(x_i;\theta),y_i)
$$

整体经验风险为：

$$
J(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell(f(x_i;\theta),y_i)
$$

全量梯度下降使用完整数据计算梯度：

$$
g_t=\nabla_\theta J(\theta_t)
$$

更新为：

$$
\theta_{t+1}=\theta_t-\eta g_t
$$

而 SGD 或 mini-batch SGD 使用一个 batch：

$$
\mathcal{B}_t \subset \mathcal{D}
$$

mini-batch 损失为：

$$
J_{\mathcal{B}_t}(\theta_t)
=
\frac{1}{|\mathcal{B}_t|}
\sum_{i\in\mathcal{B}_t}
\ell(f(x_i;\theta_t),y_i)
$$

梯度为：

$$
g_t
=
\nabla_\theta J_{\mathcal{B}_t}(\theta_t)
$$

SGD 更新为：

$$
\theta_{t+1}=\theta_t-\eta g_t
$$

---

## 三、Momentum 的核心公式

Momentum 引入一个新的变量，通常叫做 **速度 velocity** 或 **动量缓冲 momentum buffer**：

$$
v_t
$$

它用来累积历史梯度方向。

最常见的 Momentum 形式是：

$$
v_t=\beta v_{t-1}+g_t
$$

然后参数更新为：

$$
\theta_{t+1}=\theta_t-\eta v_t
$$

合起来就是：

$$
\begin{cases}
g_t=\nabla_\theta J_{\mathcal{B}_t}(\theta_t) \\
v_t=\beta v_{t-1}+g_t \\
\theta_{t+1}=\theta_t-\eta v_t
\end{cases}
$$

其中：

| 符号 | 含义 |
|---|---|
| $g_t$ | 当前 batch 的梯度 |
| $v_t$ | 当前动量项 / 速度项 |
| $v_{t-1}$ | 上一步的动量项 |
| $\beta$ | 动量系数，常见值为 0.9 |
| $\eta$ | 学习率 |
| $\theta_t$ | 当前参数 |

---

## 四、Momentum 的直觉解释

Momentum 的更新：

$$
v_t=\beta v_{t-1}+g_t
$$

可以理解为：

$$
\text{当前更新方向}
=
\text{过去方向的惯性}
+
\text{当前梯度方向}
$$

如果连续多步梯度方向相近，那么这些方向会不断累积，导致前进速度变快。

如果某个方向上的梯度来回改变，例如一会儿向左，一会儿向右，那么正负方向会互相抵消，震荡会减弱。

所以 Momentum 有两个作用：

| 现象 | Momentum 的作用 |
|---|---|
| 梯度方向长期一致 | 加速前进 |
| 梯度方向频繁变化 | 抑制震荡 |
| mini-batch 梯度噪声大 | 平滑梯度 |
| loss surface 狭长 | 更快沿主方向下降 |

---

## 五、把 Momentum 展开看：它到底记住了什么？

Momentum 的核心公式是：

$$
v_t=\beta v_{t-1}+g_t
$$

继续展开：

$$
v_t
=
\beta(\beta v_{t-2}+g_{t-1})+g_t
$$

得到：

$$
v_t
=
\beta^2 v_{t-2}
+
\beta g_{t-1}
+
g_t
$$

继续展开：

$$
v_t
=
\beta^3 v_{t-3}
+
\beta^2 g_{t-2}
+
\beta g_{t-1}
+
g_t
$$

如果初始：

$$
v_0=0
$$

则：

$$
v_t
=
g_t
+
\beta g_{t-1}
+
\beta^2 g_{t-2}
+
\cdots
+
\beta^{t-1}g_1
$$

也可以写成求和形式：

$$
v_t
=
\sum_{k=0}^{t-1}
\beta^k g_{t-k}
$$

这说明 Momentum 不是简单使用当前梯度，而是使用了历史梯度的指数加权和。

越近的梯度权重大，越远的梯度权重小：

| 梯度 | 权重 |
|---|---|
| 当前梯度 $g_t$ | $1$ |
| 上一步梯度 $g_{t-1}$ | $\beta$ |
| 上上步梯度 $g_{t-2}$ | $\beta^2$ |
| 更早梯度 $g_{t-k}$ | $\beta^k$ |

当 $\beta=0.9$ 时：

$$
g_t + 0.9g_{t-1}+0.81g_{t-2}+0.729g_{t-3}+\cdots
$$

所以 Momentum 本质上是在做：

> 历史梯度的指数加权累积。

---

## 六、Momentum 为什么可以减少震荡？

假设某个方向上梯度符号反复变化：

$$
g_1=10,\quad g_2=-10,\quad g_3=10,\quad g_4=-10
$$

普通 SGD 会直接跟着当前梯度走：

$$
\theta_{t+1}=\theta_t-\eta g_t
$$

所以会左右来回跳。

Momentum 中：

$$
v_t=\beta v_{t-1}+g_t
$$

如果 $\beta=0.9$，且 $v_0=0$：

$$
v_1=10
$$

$$
v_2=0.9\times 10-10=-1
$$

$$
v_3=0.9\times(-1)+10=9.1
$$

$$
v_4=0.9\times 9.1-10=-1.81
$$

可以看到，来回变化的方向会被历史项部分抵消，震荡幅度会被削弱。

---

## 七、Momentum 为什么可以加速下降？

假设某个方向上的梯度长期同向：

$$
g_1=g_2=g_3=\cdots=g
$$

Momentum：

$$
v_t=\beta v_{t-1}+g
$$

展开为：

$$
v_t=g+\beta g+\beta^2g+\cdots+\beta^{t-1}g
$$

这是一个等比数列：

$$
v_t
=
g\frac{1-\beta^t}{1-\beta}
$$

当 $t$ 很大时：

$$
\beta^t \to 0
$$

因此：

$$
v_t \approx \frac{g}{1-\beta}
$$

如果 $\beta=0.9$：

$$
v_t \approx \frac{g}{1-0.9}=10g
$$

这说明在长期同向的梯度方向上，Momentum 会产生更大的有效更新量。

参数更新为：

$$
\theta_{t+1}=\theta_t-\eta v_t
$$

因此在稳定下降方向上，实际步伐被放大了。

---

## 八、Momentum 的物理类比

可以把参数优化想象成一个小球在损失函数曲面上滚动。

| 优化概念 | 物理类比 |
|---|---|
| 参数 $\theta$ | 小球位置 |
| 损失函数 $J(\theta)$ | 地形高度 |
| 梯度 $g_t$ | 坡度方向 |
| 学习率 $\eta$ | 每次移动步长 |
| 动量 $v_t$ | 小球速度 |
| 动量系数 $\beta$ | 惯性保留程度 |

普通 SGD：

> 小球每一步都只根据当前坡度移动，没有惯性。

Momentum：

> 小球有速度，会保留过去运动方向，因此不会轻易被局部噪声改变方向。

---

## 九、Momentum 的另一种常见写法

有些教材把 Momentum 写成：

$$
v_t=\beta v_{t-1}-\eta g_t
$$

$$
\theta_{t+1}=\theta_t+v_t
$$

这种写法把学习率 $\eta$ 放进了 $v_t$ 里面。

而前面写法是：

$$
v_t=\beta v_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta v_t
$$

两者本质类似，只是符号和学习率放置位置不同。

对比：

| 写法 | 动量变量含义 |
|---|---|
| $v_t=\beta v_{t-1}+g_t$ | $v_t$ 表示梯度累积 |
| $v_t=\beta v_{t-1}-\eta g_t$ | $v_t$ 表示参数更新步长 |

第一种更像“累计梯度”，第二种更像“速度”。

---

## 十、从优化路径看 Momentum

假设二维参数：

$$
\theta=
\begin{bmatrix}
\theta_1 \\
\theta_2
\end{bmatrix}
$$

梯度为：

$$
g_t=
\begin{bmatrix}
\frac{\partial J}{\partial \theta_1} \\
\frac{\partial J}{\partial \theta_2}
\end{bmatrix}
$$

Momentum 中每个维度都有自己的动量：

$$
v_t=
\begin{bmatrix}
v_{t,1} \\
v_{t,2}
\end{bmatrix}
$$

更新为：

$$
v_{t,1}
=
\beta v_{t-1,1}
+
\frac{\partial J}{\partial \theta_1}
$$

$$
v_{t,2}
=
\beta v_{t-1,2}
+
\frac{\partial J}{\partial \theta_2}
$$

参数更新：

$$
\theta_{t+1,1}
=
\theta_{t,1}
-
\eta v_{t,1}
$$

$$
\theta_{t+1,2}
=
\theta_{t,2}
-
\eta v_{t,2}
$$

如果 $\theta_1$ 方向梯度频繁正负变化，动量会抵消震荡。

如果 $\theta_2$ 方向梯度长期同号，动量会累积加速。

---

## 十一、Momentum 与指数滑动平均的关系

Momentum 公式：

$$
v_t=\beta v_{t-1}+g_t
$$

严格来说，它是“未归一化”的指数加权累积。

常见指数滑动平均是：

$$
m_t=\beta m_{t-1}+(1-\beta)g_t
$$

两者差别在于是否乘了 $(1-\beta)$。

如果定义：

$$
m_t=(1-\beta)v_t
$$

那么：

$$
m_t
=
\beta m_{t-1}
+
(1-\beta)g_t
$$

所以 Momentum 可以理解为：

> 对历史梯度做指数平滑，只是有些实现没有显式乘 $(1-\beta)$。

---

## 十二、Momentum 的有效记忆长度

由于历史梯度权重是：

$$
1,\beta,\beta^2,\beta^3,\cdots
$$

当 $\beta$ 越接近 1，历史梯度保留越久。

通常可以粗略认为有效记忆长度约为：

$$
\frac{1}{1-\beta}
$$

例如：

| $\beta$ | 有效记忆长度约为 |
|---|---|
| 0.5 | 2 步 |
| 0.8 | 5 步 |
| 0.9 | 10 步 |
| 0.99 | 100 步 |

所以：

- $\beta=0$：没有动量，退化为 SGD；
- $\beta=0.9$：常见默认值；
- $\beta=0.99$：历史影响太强，可能反应迟钝或冲过头。

---

## 十三、Momentum 与学习率的关系

Momentum 会累积梯度，因此实际更新幅度可能比普通 SGD 更大。

普通 SGD：

$$
\Delta \theta_t=-\eta g_t
$$

Momentum：

$$
\Delta \theta_t=-\eta v_t
$$

当梯度长期同向时：

$$
v_t \approx \frac{g}{1-\beta}
$$

所以：

$$
\Delta \theta_t
\approx
-\eta \frac{g}{1-\beta}
$$

因此有效学习率近似为：

$$
\eta_{\text{eff}}
\approx
\frac{\eta}{1-\beta}
$$

如果：

$$
\eta=0.01,\quad \beta=0.9
$$

那么：

$$
\eta_{\text{eff}}\approx \frac{0.01}{0.1}=0.1
$$

这也是为什么加 Momentum 后，有时学习率需要重新调整。

---

## 十四、Momentum 的优点

| 优点 | 解释 |
|---|---|
| 加速收敛 | 在一致下降方向上累积梯度 |
| 减少震荡 | 在来回变化方向上抵消梯度 |
| 平滑噪声 | mini-batch 梯度存在噪声，Momentum 可降低随机性影响 |
| 适合狭长峡谷 | 能更快沿谷底方向前进 |
| 实现简单 | 只需额外维护一个动量缓冲区 |

---

## 十五、Momentum 的缺点

| 缺点 | 解释 |
|---|---|
| 可能冲过最优点 | 惯性太强时，即使接近极小值也可能继续前进 |
| 多一个超参数 | 需要设置 $\beta$ 或 momentum |
| 对学习率敏感 | 学习率过大时更容易震荡或发散 |
| 需要额外内存 | 每个参数都要维护一个同形状的动量变量 |

---

## 十六、Momentum 与 SGD 的关系

当：

$$
\beta=0
$$

Momentum 公式变为：

$$
v_t=g_t
$$

参数更新：

$$
\theta_{t+1}=\theta_t-\eta g_t
$$

这正好就是普通 SGD。

所以：

> SGD 是 Momentum 的特殊情况。

---

## 十七、Nesterov Momentum 简介

Momentum 还有一个改进版本，叫 **Nesterov Accelerated Gradient，NAG**，也叫 Nesterov Momentum。

普通 Momentum 是：

$$
g_t=\nabla J(\theta_t)
$$

$$
v_t=\beta v_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta v_t
$$

它先在当前位置 $\theta_t$ 计算梯度，再结合动量更新。

Nesterov 的思想是：

> 先按照动量方向往前看一步，再在“预测位置”计算梯度。

预测位置：

$$
\tilde{\theta}_t=\theta_t-\eta\beta v_{t-1}
$$

然后计算梯度：

$$
g_t=\nabla J(\tilde{\theta}_t)
$$

再更新：

$$
v_t=\beta v_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta v_t
$$

直觉上，Nesterov 比普通 Momentum 更“有预判能力”。

普通 Momentum：

> 我现在在这里，看看当前坡度，再带着惯性走。

Nesterov Momentum：

> 我先看看按惯性会走到哪里，再根据前方位置的坡度修正方向。

---

## 十八、Momentum 的 PyTorch 使用

PyTorch 中使用 Momentum 通常是：

```python
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(10, 1)

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9
)

x = torch.randn(32, 10)
y = torch.randn(32, 1)

criterion = nn.MSELoss()

for step in range(100):
    pred = model(x)
    loss = criterion(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

其中：

```python
momentum=0.9
```

就是动量系数。

如果要使用 Nesterov Momentum：

```python
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    nesterov=True
)
```

---

## 十九、PyTorch 中 Momentum 的底层更新理解

对于每个参数 $p$，PyTorch 大致维护一个 buffer：

```python
buf = momentum * buf + grad
p = p - lr * buf
```

数学上就是：

$$
b_t=\mu b_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta b_t
$$

其中：

| PyTorch 参数 | 数学符号 | 含义 |
|---|---|---|
| `lr` | $\eta$ | 学习率 |
| `momentum` | $\mu$ 或 $\beta$ | 动量系数 |
| `grad` | $g_t$ | 当前梯度 |
| `momentum_buffer` | $b_t$ | 动量缓冲区 |
| `param` | $\theta_t$ | 参数 |

---

## 二十、手写一个简化版 Momentum Optimizer

下面是一个不使用 `argparse` 的简化版 Momentum 更新示例：

```python
import torch

class SimpleMomentumSGD:
    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.buffers = {}

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue

            grad = p.grad

            if p not in self.buffers:
                self.buffers[p] = torch.zeros_like(p)

            buf = self.buffers[p]
            buf.mul_(self.momentum).add_(grad)

            p.data.add_(buf, alpha=-self.lr)
```

使用方式：

```python
model = torch.nn.Linear(10, 1)
optimizer = SimpleMomentumSGD(model.parameters(), lr=0.01, momentum=0.9)
criterion = torch.nn.MSELoss()

x = torch.randn(32, 10)
y = torch.randn(32, 1)

for step in range(100):
    pred = model(x)
    loss = criterion(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

核心逻辑就是：

```python
buf.mul_(momentum).add_(grad)
p.data.add_(buf, alpha=-lr)
```

对应公式：

$$
b_t=\mu b_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta b_t
$$

---

## 二十一、Momentum 与 Adam 的关系

Adam 可以看作在 Momentum 的基础上进一步加入了梯度平方的自适应缩放。

Momentum 维护一阶动量：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

Adam 也维护一阶动量：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

同时维护二阶动量：

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

然后更新：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

所以可以粗略理解：

| 优化器 | 核心思想 |
|---|---|
| SGD | 当前梯度下降 |
| Momentum | 当前梯度 + 历史方向惯性 |
| RMSProp | 根据历史平方梯度调整学习率 |
| Adam | Momentum + RMSProp |

---

## 二十二、Momentum 面试常见问题

### 1. Momentum 是什么？

Momentum 是 SGD 的改进方法，它引入动量变量，累积历史梯度方向，使参数更新具有惯性，从而加速稳定方向上的下降，并减少震荡方向上的来回摆动。

---

### 2. Momentum 的公式是什么？

$$
g_t=\nabla_\theta J_{\mathcal{B}_t}(\theta_t)
$$

$$
v_t=\beta v_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta v_t
$$

---

### 3. Momentum 为什么能加速收敛？

如果梯度方向长期一致，动量项会不断累积：

$$
v_t=g+\beta g+\beta^2g+\cdots
$$

当 $t$ 足够大时：

$$
v_t\approx \frac{g}{1-\beta}
$$

因此稳定方向上的更新幅度会变大，收敛速度提高。

---

### 4. Momentum 为什么能减少震荡？

如果某个方向梯度反复改变符号，历史梯度和当前梯度会互相抵消，使该方向上的更新幅度变小，从而减少震荡。

---

### 5. momentum 参数一般取多少？

常见取值是：

$$
\beta=0.9
$$

也可以尝试：

$$
0.8,\ 0.9,\ 0.95,\ 0.99
$$

但 $\beta$ 越大，历史影响越强，惯性越大，也更可能冲过最优点。

---

### 6. Momentum 和 Nesterov Momentum 有什么区别？

普通 Momentum 在当前位置计算梯度。

Nesterov Momentum 先沿动量方向前进一步，在预测位置计算梯度，因此具有一定的前瞻性，通常更新更稳。

---

## 二十三、一页总结

| 项目 | 内容 |
|---|---|
| 核心目的 | 加速 SGD，减少震荡 |
| 核心变量 | 动量项 $v_t$ |
| 核心公式 | $v_t=\beta v_{t-1}+g_t$，$\theta_{t+1}=\theta_t-\eta v_t$ |
| 本质 | 历史梯度的指数加权累积 |
| 优点 | 加速稳定方向，抑制震荡，平滑 mini-batch 噪声 |
| 缺点 | 可能冲过最优点，对学习率敏感，多一个超参数 |
| 常见参数 | `momentum=0.9` |
| PyTorch | `torch.optim.SGD(..., momentum=0.9)` |
| 特殊情况 | $\beta=0$ 时退化为普通 SGD |
| 改进版本 | Nesterov Momentum |

---

## 二十四、最核心的一句话

Momentum 的本质是：

> 在 SGD 中加入历史梯度的指数加权累积，让参数更新拥有“惯性”；一致方向被加速，震荡方向被抵消。

