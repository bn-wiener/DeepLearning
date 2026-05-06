# Adam 优化器详细解析

## 一、从最基本的梯度下降开始

假设模型参数为：

$$
\theta \in \mathbb{R}^d
$$

损失函数为：

$$
L(\theta)
$$

目标是最小化损失函数：

$$
\min_{\theta} L(\theta)
$$

在第 $t$ 次迭代时，当前参数为：

$$
\theta_t
$$

梯度为：

$$
g_t = \nabla_{\theta} L(\theta_t)
$$

最普通的梯度下降更新公式是：

$$
\theta_{t+1} = \theta_t - \eta g_t
$$

其中：

$$
\eta
$$

是学习率。

---

## 二、普通梯度下降的问题

普通梯度下降只使用当前梯度 $g_t$，没有利用历史梯度信息。

| 问题 | 解释 |
|---|---|
| 容易震荡 | 如果某些方向梯度变化剧烈，参数会来回摆动 |
| 收敛慢 | 对平缓方向更新不足 |
| 学习率难调 | 一个统一学习率不一定适合所有参数 |
| 对稀疏梯度不友好 | 某些参数很少被更新，统一学习率可能不合适 |

因此，Adam 的核心思想就是：

> 不要只看当前梯度，而是同时利用历史梯度的一阶统计量和二阶统计量。

---

# 三、Adam 的核心思想

Adam 的名字来自：

$$
\text{Adaptive Moment Estimation}
$$

也就是：

> 自适应矩估计。

这里的 “Moment” 可以理解为统计学中的矩。

| 名称 | 数学含义 | 在 Adam 中的作用 |
|---|---|---|
| 一阶矩 | 均值 | 估计梯度的平均方向 |
| 二阶矩 | 平方的均值 | 估计梯度幅度或能量 |

Adam 对每个参数都维护两个变量：

$$
m_t
$$

和

$$
v_t
$$

其中：

- $m_t$ 是一阶动量，类似 Momentum；
- $v_t$ 是二阶动量，类似 RMSProp。

---

# 四、Adam 的完整公式

Adam 在第 $t$ 步的完整计算过程如下。

---

## 4.1 计算当前梯度

$$
g_t = \nabla_{\theta} L(\theta_t)
$$

其中：

| 符号 | 含义 |
|---|---|
| $\theta_t$ | 第 $t$ 步的参数 |
| $L(\theta_t)$ | 当前参数下的损失 |
| $g_t$ | 当前梯度 |

如果参数是向量，那么梯度也是向量：

$$
\theta_t =
\begin{bmatrix}
\theta_{t,1} \\
\theta_{t,2} \\
\vdots \\
\theta_{t,d}
\end{bmatrix}
$$

$$
g_t =
\begin{bmatrix}
g_{t,1} \\
g_{t,2} \\
\vdots \\
g_{t,d}
\end{bmatrix}
$$

Adam 是逐元素更新的，也就是说每一个参数都有自己对应的 $m_t$、$v_t$ 和自适应学习率。

---

## 4.2 一阶动量估计

Adam 使用指数滑动平均来估计梯度的一阶矩：

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$

其中：

| 符号 | 含义 |
|---|---|
| $m_t$ | 第 $t$ 步的一阶动量 |
| $m_{t-1}$ | 上一步的一阶动量 |
| $g_t$ | 当前梯度 |
| $\beta_1$ | 一阶动量衰减系数 |

Adam 默认：

$$
\beta_1 = 0.9
$$

所以：

$$
m_t = 0.9m_{t-1} + 0.1g_t
$$

这表示：

> 当前的一阶动量主要保留过去的方向，同时吸收一部分当前梯度。

---

## 4.3 一阶动量的展开形式

假设：

$$
m_0 = 0
$$

则：

$$
m_1 = \beta_1 m_0 + (1-\beta_1)g_1
$$

因为 $m_0 = 0$，所以：

$$
m_1 = (1-\beta_1)g_1
$$

继续：

$$
m_2 = \beta_1 m_1 + (1-\beta_1)g_2
$$

代入 $m_1$：

$$
m_2 = \beta_1(1-\beta_1)g_1 + (1-\beta_1)g_2
$$

即：

$$
m_2 = (1-\beta_1)(\beta_1 g_1 + g_2)
$$

继续展开到一般形式：

$$
m_t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i}g_i
$$

这说明：

> $m_t$ 是历史梯度的指数加权平均，越近的梯度权重越大，越远的梯度权重越小。

---

## 4.4 二阶动量估计

Adam 还维护梯度平方的指数滑动平均：

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

这里的平方是逐元素平方：

$$
g_t^2 =
\begin{bmatrix}
g_{t,1}^2 \\
g_{t,2}^2 \\
\vdots \\
g_{t,d}^2
\end{bmatrix}
$$

其中：

| 符号 | 含义 |
|---|---|
| $v_t$ | 第 $t$ 步的二阶动量 |
| $v_{t-1}$ | 上一步的二阶动量 |
| $g_t^2$ | 当前梯度的逐元素平方 |
| $\beta_2$ | 二阶动量衰减系数 |

Adam 默认：

$$
\beta_2 = 0.999
$$

所以：

$$
v_t = 0.999v_{t-1} + 0.001g_t^2
$$

这表示：

> 二阶动量变化得更慢，它用来估计每个参数方向上的历史梯度强度。

---

## 4.5 二阶动量的展开形式

同样假设：

$$
v_0 = 0
$$

则：

$$
v_t = (1-\beta_2)\sum_{i=1}^{t}\beta_2^{t-i}g_i^2
$$

这说明：

> $v_t$ 是历史梯度平方的指数加权平均。

如果某个参数方向上的梯度长期较大，那么对应的 $v_t$ 会较大；

如果某个参数方向上的梯度长期较小，那么对应的 $v_t$ 会较小。

---

# 五、为什么 Adam 需要偏差修正？

Adam 初始化时通常设：

$$
m_0 = 0
$$

$$
v_0 = 0
$$

但是在训练初期，由于 $m_0$ 和 $v_0$ 都是 0，指数滑动平均会偏向 0。

例如第一步：

$$
m_1 = (1-\beta_1)g_1
$$

如果：

$$
\beta_1 = 0.9
$$

那么：

$$
m_1 = 0.1g_1
$$

这明显比真实梯度平均值偏小。

类似地：

$$
v_1 = (1-\beta_2)g_1^2
$$

如果：

$$
\beta_2 = 0.999
$$

那么：

$$
v_1 = 0.001g_1^2
$$

这个值更严重地偏小。

---

## 5.1 一阶动量偏差修正

Adam 对 $m_t$ 做修正：

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t}
$$

其中：

$$
\hat{m}_t
$$

表示修正后的一阶动量。

为什么除以：

$$
1-\beta_1^t
$$

因为 $m_t$ 的权重总和不是 1，而是：

$$
(1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i}
$$

这是一个等比数列：

$$
(1-\beta_1)(1+\beta_1+\beta_1^2+\cdots+\beta_1^{t-1})
$$

等比求和：

$$
1+\beta_1+\beta_1^2+\cdots+\beta_1^{t-1}
=
\frac{1-\beta_1^t}{1-\beta_1}
$$

所以：

$$
(1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i}
=
1-\beta_1^t
$$

因此，需要除以：

$$
1-\beta_1^t
$$

让权重总和恢复到接近 1。

---

## 5.2 二阶动量偏差修正

类似地，Adam 对 $v_t$ 做修正：

$$
\hat{v}_t = \frac{v_t}{1-\beta_2^t}
$$

其中：

$$
\hat{v}_t
$$

表示修正后的二阶动量。

---

# 六、Adam 的最终参数更新公式

Adam 的完整更新为：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

其中：

| 符号 | 含义 |
|---|---|
| $\theta_t$ | 当前参数 |
| $\theta_{t+1}$ | 更新后的参数 |
| $\eta$ | 全局学习率 |
| $\hat{m}_t$ | 偏差修正后的一阶动量 |
| $\hat{v}_t$ | 偏差修正后的二阶动量 |
| $\epsilon$ | 防止除零的小常数 |

Adam 默认参数通常是：

$$
\eta = 0.001
$$

$$
\beta_1 = 0.9
$$

$$
\beta_2 = 0.999
$$

$$
\epsilon = 10^{-8}
$$

---

# 七、Adam 的完整算法流程

初始化：

$$
m_0 = 0
$$

$$
v_0 = 0
$$

$$
t = 0
$$

对于每一步训练：

$$
t = t + 1
$$

计算梯度：

$$
g_t = \nabla_{\theta} L(\theta_t)
$$

更新一阶动量：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t
$$

更新二阶动量：

$$
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2
$$

偏差修正：

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t = \frac{v_t}{1-\beta_2^t}
$$

更新参数：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

---

# 八、从逐元素角度理解 Adam

对于第 $j$ 个参数：

$$
\theta_{t,j}
$$

当前梯度为：

$$
g_{t,j}
$$

Adam 的一阶动量为：

$$
m_{t,j}
=
\beta_1 m_{t-1,j}
+
(1-\beta_1)g_{t,j}
$$

二阶动量为：

$$
v_{t,j}
=
\beta_2 v_{t-1,j}
+
(1-\beta_2)g_{t,j}^2
$$

偏差修正后：

$$
\hat{m}_{t,j}
=
\frac{m_{t,j}}{1-\beta_1^t}
$$

$$
\hat{v}_{t,j}
=
\frac{v_{t,j}}{1-\beta_2^t}
$$

最终更新：

$$
\theta_{t+1,j}
=
\theta_{t,j}
-
\eta
\frac{\hat{m}_{t,j}}{\sqrt{\hat{v}_{t,j}}+\epsilon}
$$

也就是说：

> Adam 为每一个参数单独计算一个自适应更新幅度。

---

# 九、Adam 为什么能自适应学习率？

观察更新公式：

$$
\Delta \theta_t
=
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

其中分母：

$$
\sqrt{\hat{v}_t}
$$

表示历史梯度平方均值的平方根，可以理解为梯度的 RMS，即均方根。

如果某个参数方向梯度一直很大，那么：

$$
\hat{v}_{t,j}
$$

会变大，于是：

$$
\frac{1}{\sqrt{\hat{v}_{t,j}}+\epsilon}
$$

会变小。

所以该参数的有效学习率变小。

如果某个参数方向梯度一直很小，那么：

$$
\hat{v}_{t,j}
$$

会较小，于是该参数的有效学习率相对变大。

因此，Adam 的有效学习率可以写成：

$$
\eta_{t,j}^{\text{eff}}
=
\frac{\eta}{\sqrt{\hat{v}_{t,j}}+\epsilon}
$$

于是更新为：

$$
\theta_{t+1,j}
=
\theta_{t,j}
-
\eta_{t,j}^{\text{eff}}
\hat{m}_{t,j}
$$

这就是 Adam 自适应学习率的来源。

---

# 十、Adam 与 Momentum 的关系

Momentum 的更新通常写为：

$$
v_t = \mu v_{t-1} + g_t
$$

$$
\theta_{t+1} = \theta_t - \eta v_t
$$

或者写成指数平均形式：

$$
m_t = \beta m_{t-1} + (1-\beta)g_t
$$

$$
\theta_{t+1} = \theta_t - \eta m_t
$$

Momentum 的核心是：

> 利用历史梯度方向，让参数更新方向更平滑，减少震荡，加速一致方向上的收敛。

Adam 中的 $m_t$ 本质上就是 Momentum 的思想。

所以 Adam 继承了 Momentum 的优点：

| 优点 | 说明 |
|---|---|
| 减少震荡 | 历史梯度平均后方向更稳定 |
| 加速收敛 | 多次一致方向会累积动量 |
| 抑制噪声 | 单次异常梯度不会完全决定更新方向 |

---

# 十一、Adam 与 RMSProp 的关系

RMSProp 的核心公式是：

$$
s_t = \rho s_{t-1} + (1-\rho)g_t^2
$$

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{g_t}{\sqrt{s_t}+\epsilon}
$$

RMSProp 使用梯度平方的指数滑动平均来缩放当前梯度。

Adam 中的 $v_t$ 本质上就是 RMSProp 的思想。

区别是：

| 对比 | RMSProp | Adam |
|---|---|---|
| 一阶动量 | 通常不用或可选 | 使用 $m_t$ |
| 二阶动量 | 使用 $s_t$ | 使用 $v_t$ |
| 偏差修正 | 通常没有 | 有 |
| 更新方向 | 当前梯度 $g_t$ | 动量梯度 $\hat{m}_t$ |

因此可以粗略理解为：

$$
\text{Adam}
=
\text{Momentum}
+
\text{RMSProp}
+
\text{Bias Correction}
$$

---

# 十二、Adam 的直观理解

Adam 的更新公式：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

可以拆成两部分理解。

---

## 12.1 分子：往哪个方向走

$$
\hat{m}_t
$$

表示历史梯度的平均方向。

它回答的是：

> 参数应该朝哪个方向更新？

如果历史梯度方向比较一致，那么 $\hat{m}_t$ 会比较稳定；

如果梯度方向来回变化，那么 $\hat{m}_t$ 会互相抵消，更新变小。

---

## 12.2 分母：步子应该多大

$$
\sqrt{\hat{v}_t}+\epsilon
$$

表示历史梯度幅度的估计。

它回答的是：

> 这个方向上的更新幅度应该被放大还是缩小？

如果某个方向梯度大，分母大，步子变小；

如果某个方向梯度小，分母小，步子相对变大。

---

## 12.3 总结一句话

Adam 的核心就是：

> 用一阶动量决定更新方向，用二阶动量调整每个参数的更新尺度。

---

# 十三、为什么 Adam 对稀疏梯度友好？

在 NLP、推荐系统、Embedding 层中，经常出现稀疏梯度。

例如一个词表很大，但每个 batch 只出现少量 token。

对于很少出现的参数，它们对应的梯度长期为 0，偶尔才有非零梯度。

Adam 对每个参数维护自己的：

$$
v_{t,j}
$$

如果某个参数很少被更新，那么它的历史二阶动量通常较小。

于是：

$$
\frac{\eta}{\sqrt{\hat{v}_{t,j}}+\epsilon}
$$

会相对较大。

因此，当这个稀疏参数终于出现梯度时，它能得到相对更明显的更新。

这就是 Adam 对稀疏梯度友好的原因之一。

---

# 十四、Adam 的底层数学结构

从更抽象的角度看，Adam 的更新可以写成：

$$
\theta_{t+1}
=
\theta_t
-
\alpha_t D_t^{-1} \hat{m}_t
$$

其中：

$$
D_t = \text{diag}(\sqrt{\hat{v}_t}+\epsilon)
$$

也就是说，Adam 相当于使用了一个对角预条件矩阵：

$$
D_t^{-1}
$$

其中：

$$
D_t^{-1}
=
\text{diag}
\left(
\frac{1}{\sqrt{\hat{v}_{t,1}}+\epsilon},
\frac{1}{\sqrt{\hat{v}_{t,2}}+\epsilon},
\cdots,
\frac{1}{\sqrt{\hat{v}_{t,d}}+\epsilon}
\right)
$$

所以 Adam 可以理解为：

> 对每个参数方向进行不同尺度的梯度预处理。

普通 SGD 是：

$$
\theta_{t+1}
=
\theta_t
-
\eta g_t
$$

Adam 是：

$$
\theta_{t+1}
=
\theta_t
-
\eta D_t^{-1}\hat{m}_t
$$

区别在于：

| 优化器 | 更新方向 | 是否自适应缩放 |
|---|---|---|
| SGD | $g_t$ | 否 |
| Momentum | 历史平均梯度 | 否 |
| RMSProp | 当前梯度 | 是 |
| Adam | 历史平均梯度 | 是 |

---

# 十五、Adam 中各超参数的意义

## 15.1 学习率 $\eta$

默认：

$$
\eta = 10^{-3}
$$

控制整体更新幅度。

如果学习率太大，可能出现：

| 现象 | 原因 |
|---|---|
| loss 震荡 | 参数跨过最优区域 |
| loss 发散 | 更新幅度过大 |
| NaN | 梯度或参数数值爆炸 |

如果学习率太小，可能出现：

| 现象 | 原因 |
|---|---|
| 收敛很慢 | 每步更新太小 |
| 训练停滞 | 参数变化不明显 |

---

## 15.2 $\beta_1$

默认：

$$
\beta_1 = 0.9
$$

控制一阶动量的平滑程度。

如果 $\beta_1$ 较大：

| 影响 | 解释 |
|---|---|
| 动量更平滑 | 历史梯度影响更大 |
| 对噪声不敏感 | 单次梯度影响较小 |
| 响应变慢 | 当前梯度改变方向时跟随较慢 |

如果 $\beta_1$ 较小：

| 影响 | 解释 |
|---|---|
| 响应更快 | 当前梯度影响更大 |
| 噪声更大 | 更新方向更不稳定 |

---

## 15.3 $\beta_2$

默认：

$$
\beta_2 = 0.999
$$

控制二阶动量的平滑程度。

如果 $\beta_2$ 较大：

| 影响 | 解释 |
|---|---|
| 二阶估计更稳定 | 梯度尺度估计更平滑 |
| 变化更慢 | 对新的梯度幅度变化反应较慢 |

如果 $\beta_2$ 较小：

| 影响 | 解释 |
|---|---|
| 自适应缩放更敏感 | 最近梯度平方影响更大 |
| 可能不稳定 | 学习率缩放变化更剧烈 |

---

## 15.4 $\epsilon$

默认：

$$
\epsilon = 10^{-8}
$$

作用是防止分母为 0：

$$
\sqrt{\hat{v}_t}+\epsilon
$$

如果没有 $\epsilon$，当某个参数的历史梯度平方为 0 时，会出现除零问题。

---

# 十六、Adam 的优点

| 优点 | 解释 |
|---|---|
| 收敛速度快 | 结合动量和自适应学习率 |
| 学习率相对好调 | 默认 $10^{-3}$ 通常可作为起点 |
| 适合稀疏梯度 | 每个参数有独立的自适应缩放 |
| 对不同参数尺度友好 | 梯度大的参数自动缩小步长 |
| 训练初期表现好 | 偏差修正改善早期估计 |

---

# 十七、Adam 的缺点

| 缺点 | 解释 |
|---|---|
| 泛化能力有时不如 SGD | 尤其在部分视觉任务中，SGD + Momentum 可能测试集表现更好 |
| 可能收敛到较差极小值 | 自适应学习率可能改变优化轨迹 |
| 对 weight decay 处理要注意 | Adam 原始 L2 正则和真正的权重衰减不完全等价 |
| 内存开销更大 | 每个参数需要额外存储 $m_t$ 和 $v_t$ |
| 超参数仍然重要 | 学习率、$\beta_1$、$\beta_2$、weight decay 都会影响结果 |

---

# 十八、Adam 的内存开销

假设模型参数数量为：

$$
N
$$

普通 SGD 只需要存储参数：

$$
\theta
$$

Momentum 需要额外存储动量：

$$
m
$$

Adam 需要额外存储：

$$
m
$$

和

$$
v
$$

所以 Adam 的优化器状态大约是参数量的两倍。

如果参数本身占用：

$$
N
$$

个浮点数，那么 Adam 额外需要：

$$
2N
$$

个浮点数用于优化器状态。

因此总计大约是：

$$
3N
$$

个浮点数，不包括梯度、激活值等其他训练开销。

---

# 十九、Adam 与 AdamW 的区别

## 19.1 Adam 中的 L2 正则

如果损失函数加入 L2 正则：

$$
L_{\text{total}}(\theta)
=
L(\theta)
+
\frac{\lambda}{2}\|\theta\|_2^2
$$

那么梯度变成：

$$
g_t
=
\nabla_{\theta}L(\theta_t)
+
\lambda \theta_t
$$

然后 Adam 会把这个包含正则项的梯度放入 $m_t$ 和 $v_t$ 中。

也就是说，L2 正则项也会被 Adam 的自适应学习率缩放。

---

## 19.2 AdamW 中的权重衰减

AdamW 将权重衰减从梯度更新中解耦出来。

AdamW 的更新可以写成：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
-
\eta \lambda \theta_t
$$

或者等价写成：

$$
\theta_{t+1}
=
(1-\eta\lambda)\theta_t
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

其中：

$$
\lambda
$$

是 weight decay 系数。

AdamW 的核心区别是：

> 权重衰减直接作用在参数上，而不是作为梯度的一部分被 Adam 自适应缩放。

因此，在 Transformer、大模型训练中，AdamW 比 Adam 更常用。

---

# 二十、PyTorch 中 Adam 的使用

## 20.1 基本用法

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 1)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.0
)

x = torch.randn(32, 10)
y = torch.randn(32, 1)

criterion = nn.MSELoss()

pred = model(x)
loss = criterion(pred, y)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

---

## 20.2 AdamW 用法

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=1e-2
)
```

在很多现代深度学习任务中，尤其是 Transformer 类模型，通常优先考虑：

```python
torch.optim.AdamW
```

而不是：

```python
torch.optim.Adam
```

---

# 二十一、手写一个简化版 Adam

下面是一个便于理解的简化实现。

```python
import torch

class SimpleAdam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

        self.m = []
        self.v = []

        for p in self.params:
            self.m.append(torch.zeros_like(p))
            self.v.append(torch.zeros_like(p))

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        self.t += 1

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            g = p.grad

            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            update = self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)

            p.data = p.data - update
```

这个版本对应的核心公式就是：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t = \frac{v_t}{1-\beta_2^t}
$$

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

---

# 二十二、Adam 的一个数值例子

为了更直观看 Adam 的计算过程，考虑一个一维参数：

$$
\theta_0 = 1.0
$$

假设第一步梯度为：

$$
g_1 = 0.5
$$

Adam 参数为：

$$
\eta = 0.001
$$

$$
\beta_1 = 0.9
$$

$$
\beta_2 = 0.999
$$

$$
\epsilon = 10^{-8}
$$

初始化：

$$
m_0 = 0
$$

$$
v_0 = 0
$$

第一步一阶动量：

$$
m_1 = 0.9 \times 0 + 0.1 \times 0.5
$$

$$
m_1 = 0.05
$$

第一步二阶动量：

$$
v_1 = 0.999 \times 0 + 0.001 \times 0.5^2
$$

$$
v_1 = 0.00025
$$

偏差修正：

$$
\hat{m}_1 = \frac{0.05}{1-0.9^1}
$$

$$
\hat{m}_1 = \frac{0.05}{0.1} = 0.5
$$

$$
\hat{v}_1 = \frac{0.00025}{1-0.999^1}
$$

$$
\hat{v}_1 = \frac{0.00025}{0.001} = 0.25
$$

参数更新：

$$
\theta_1
=
1.0
-
0.001
\frac{0.5}{\sqrt{0.25}+10^{-8}}
$$

因为：

$$
\sqrt{0.25}=0.5
$$

所以：

$$
\theta_1
\approx
1.0
-
0.001
\frac{0.5}{0.5}
$$

$$
\theta_1
\approx
1.0 - 0.001
$$

$$
\theta_1
=
0.999
$$

可以看到，第一步经过偏差修正后，Adam 的更新方向和当前梯度方向一致，但幅度被二阶动量归一化了。

---

# 二十三、Adam 和 SGD 的对比

| 对比项 | SGD | Momentum | RMSProp | Adam |
|---|---|---|---|---|
| 使用当前梯度 | 是 | 是 | 是 | 是 |
| 使用历史梯度方向 | 否 | 是 | 否 | 是 |
| 使用梯度平方 | 否 | 否 | 是 | 是 |
| 自适应学习率 | 否 | 否 | 是 | 是 |
| 偏差修正 | 否 | 否 | 通常无 | 是 |
| 内存开销 | 低 | 中 | 中 | 高 |
| 常见用途 | 泛化要求高的视觉任务 | CNN、传统深度网络 | 非平稳目标 | Transformer、NLP、推荐、通用深度学习 |

---

# 二十四、Adam 常见训练现象解释

## 24.1 为什么 Adam 初期下降很快？

因为 Adam 同时具备：

- $m_t$ 的动量加速能力；
- $v_t$ 的自适应缩放能力。

在训练初期，参数距离较优区域较远，Adam 能快速找到有效下降方向。

---

## 24.2 为什么 Adam 有时泛化不如 SGD？

这是经验上经常出现的现象。

一个常见解释是：

> Adam 的自适应学习率会改变不同参数方向上的更新比例，使优化轨迹更容易偏向某些 sharp minima，而 SGD 的噪声和统一学习率可能更容易找到泛化较好的 flat minima。

简单说：

| 优化器 | 倾向 |
|---|---|
| Adam | 训练快，调参方便 |
| SGD + Momentum | 有时泛化更好，但更依赖学习率调度 |

---

## 24.3 为什么 Transformer 常用 AdamW？

因为 Transformer 参数量大、训练不稳定因素多，而且经常需要 weight decay 正则。

AdamW 的解耦权重衰减更适合这类模型。

常见组合是：

$$
\text{AdamW} + \text{Learning Rate Warmup} + \text{Cosine Decay}
$$

---

# 二十五、Adam 中 Bias Correction 的直观意义

没有偏差修正时，训练初期：

$$
m_t
$$

和：

$$
v_t
$$

都会偏小。

尤其是：

$$
v_t
$$

因为：

$$
\beta_2 = 0.999
$$

前几步会非常小。

如果直接使用：

$$
\frac{m_t}{\sqrt{v_t}+\epsilon}
$$

可能导致早期步长估计不稳定。

偏差修正后的：

$$
\hat{m}_t
$$

和：

$$
\hat{v}_t
$$

更接近真实的一阶矩和二阶矩估计。

因此，bias correction 的作用是：

> 修正初始化为 0 带来的早期估计偏小问题。

---

# 二十六、Adam 的面试高频问题

## 1. Adam 是什么？

Adam 是一种自适应学习率优化算法，它结合了 Momentum 的一阶动量和 RMSProp 的二阶动量，并使用偏差修正改善训练初期的估计。

---

## 2. Adam 的核心公式是什么？

$$
m_t = \beta_1m_{t-1} + (1-\beta_1)g_t
$$

$$
v_t = \beta_2v_{t-1} + (1-\beta_2)g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t = \frac{v_t}{1-\beta_2^t}
$$

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

---

## 3. Adam 中 $m_t$ 和 $v_t$ 分别代表什么？

$m_t$ 是一阶动量，表示历史梯度的指数滑动平均，用来估计更新方向。

$v_t$ 是二阶动量，表示历史梯度平方的指数滑动平均，用来调整每个参数的学习率。

---

## 4. Adam 为什么要做偏差修正？

因为：

$$
m_0 = 0
$$

$$
v_0 = 0
$$

在训练初期，指数滑动平均会偏向 0。

所以需要：

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t = \frac{v_t}{1-\beta_2^t}
$$

来修正早期估计偏差。

---

## 5. Adam 为什么能自适应学习率？

因为每个参数的更新都被：

$$
\sqrt{\hat{v}_{t,j}}+\epsilon
$$

缩放。

如果某个参数历史梯度大，分母大，有效学习率小；

如果某个参数历史梯度小，分母小，有效学习率相对大。

---

## 6. Adam 和 RMSProp 有什么区别？

RMSProp 主要使用二阶动量来缩放当前梯度；

Adam 不仅使用二阶动量，还使用一阶动量，并且有偏差修正。

---

## 7. Adam 和 Momentum 有什么区别？

Momentum 只使用一阶动量平滑梯度方向；

Adam 在此基础上增加了二阶动量，用来给每个参数自适应调整更新幅度。

---

## 8. Adam 和 AdamW 有什么区别？

Adam 中的 weight decay 通常等价于把 L2 正则加入梯度中，然后一起经过自适应缩放。

AdamW 将 weight decay 从梯度更新中解耦，直接作用在参数上。

AdamW 更新形式：

$$
\theta_{t+1}
=
(1-\eta\lambda)\theta_t
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

---

# 二十七、Adam 一页速记版

| 记忆点 | 内容 |
|---|---|
| 全称 | Adaptive Moment Estimation |
| 核心思想 | Momentum + RMSProp + Bias Correction |
| 一阶动量 | $m_t = \beta_1m_{t-1} + (1-\beta_1)g_t$ |
| 二阶动量 | $v_t = \beta_2v_{t-1} + (1-\beta_2)g_t^2$ |
| 偏差修正 | $\hat{m}_t = \frac{m_t}{1-\beta_1^t}$，$\hat{v}_t = \frac{v_t}{1-\beta_2^t}$ |
| 参数更新 | $\theta_{t+1}=\theta_t-\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$ |
| 默认学习率 | $10^{-3}$ |
| 默认 $\beta_1$ | $0.9$ |
| 默认 $\beta_2$ | $0.999$ |
| 默认 $\epsilon$ | $10^{-8}$ |
| 优点 | 收敛快、适合稀疏梯度、对不同参数尺度自适应 |
| 缺点 | 内存大、泛化有时不如 SGD、weight decay 要注意 |
| 工程推荐 | 现代深度学习常优先用 AdamW |

---

# 二十八、最终总结

Adam 的本质是：

$$
\boxed{
\text{Adam}
=
\text{一阶动量估计}
+
\text{二阶动量估计}
+
\text{偏差修正}
}
$$

它的完整更新公式是：

$$
\boxed{
\theta_{t+1}
=
\theta_t
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
}
$$

其中：

$$
\boxed{
m_t = \beta_1m_{t-1} + (1-\beta_1)g_t
}
$$

$$
\boxed{
v_t = \beta_2v_{t-1} + (1-\beta_2)g_t^2
}
$$

$$
\boxed{
\hat{m}_t = \frac{m_t}{1-\beta_1^t}
}
$$

$$
\boxed{
\hat{v}_t = \frac{v_t}{1-\beta_2^t}
}
$$

从直觉上说：

> Adam 用 $m_t$ 记住“应该往哪里走”，用 $v_t$ 判断“每个方向步子应该多大”，再用偏差修正解决训练初期估计不准的问题。

在实际工程中：

| 场景 | 推荐 |
|---|---|
| 普通深度学习任务 | Adam 可以作为强基线 |
| Transformer / 大模型 | AdamW 更常用 |
| 追求泛化的图像分类 | SGD + Momentum 也值得尝试 |
| 稀疏特征 / NLP / Embedding | Adam / AdamW 通常表现较好 |

