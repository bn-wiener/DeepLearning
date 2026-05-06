# AdaGrad 优化器详细解析

> AdaGrad（Adaptive Gradient Algorithm，自适应梯度算法）是深度学习优化器中的经典方法之一。它在 SGD 的基础上引入了 **参数级别的自适应学习率**，尤其适合稀疏特征场景，例如 NLP、推荐系统和 Embedding 学习。

---

## 目录

1. [AdaGrad 解决什么问题](#一adagrad-解决什么问题)
2. [核心思想](#二adagrad-的核心思想)
3. [标量形式](#三adagrad-的标量形式)
4. [向量形式](#四adagrad-的向量形式)
5. [矩阵形式](#五adagrad-的矩阵形式)
6. [逐步计算流程](#六adagrad-的逐步计算流程)
7. [单参数理解](#七用单个参数理解-adagrad)
8. [为什么适合稀疏特征](#八adagrad-为什么适合稀疏特征)
9. [几何直觉](#九adagrad-的几何直觉)
10. [与 SGD 对比](#十adagrad-和-sgd-的对比)
11. [与 Momentum 对比](#十一adagrad-和-momentum-的区别)
12. [底层数学含义](#十二adagrad-的底层数学含义)
13. [为什么使用梯度平方](#十三为什么使用梯度平方)
14. [为什么分母是平方根](#十四为什么分母是-sqrtg_t)
15. [为什么需要 epsilon](#十五为什么需要-epsilon)
16. [学习率为什么会越来越小](#十六adagrad-的学习率为什么会越来越小)
17. [优点](#十七adagrad-的主要优点)
18. [缺点](#十八adagrad-的主要缺点)
19. [与 RMSProp、Adam 的关系](#十九adagradrmspropadam-的关系)
20. [PyTorch 实现](#二十adagrad-的-pytorch-实现)
21. [手写简化版 AdaGrad](#二十一手写一个简化版-adagrad)
22. [数值例子](#二十二数值例子理解-adagrad-如何缩小学习率)
23. [计算图理解](#二十三adagrad-的计算图理解)
24. [AdaGrad 是否改变梯度方向](#二十四adagrad-是否改变梯度方向)
25. [面试高频问题](#二十五adagrad-的面试高频问题)
26. [一页速记版](#二十六一页速记版)
27. [核心总结](#二十七核心总结)

---

# 一、AdaGrad 解决什么问题？

普通 SGD 的参数更新为：

$$
\theta_{t+1}=\theta_t-\eta g_t
$$

其中：

$$
g_t=\nabla_\theta J(\theta_t)
$$

| 符号 | 含义 |
|---|---|
| $\theta_t$ | 第 $t$ 步的模型参数 |
| $J(\theta)$ | 损失函数 |
| $g_t$ | 当前梯度 |
| $\eta$ | 全局学习率 |

SGD 的问题是：**所有参数共享同一个学习率 $\eta$**。

但是在神经网络中，不同参数的梯度统计特征可能完全不同：

| 参数类型 | 可能现象 |
|---|---|
| 高频出现的参数 | 梯度经常较大，更新频繁 |
| 低频出现的参数 | 梯度稀疏，更新机会少 |
| 不同层参数 | 梯度尺度差异大 |
| Embedding 参数 | 有些 token 经常出现，有些 token 很少出现 |

如果所有参数都使用同一个学习率，就可能出现：

$$
\text{某些参数更新过大，某些参数更新不足}
$$

AdaGrad 的核心思想是：

$$
\boxed{\text{让每个参数拥有自己的学习率}}
$$

并且：

$$
\boxed{\text{历史梯度越大，当前学习率越小；历史梯度越小，当前学习率越大}}
$$

---

# 二、AdaGrad 的核心思想

AdaGrad 会累计每个参数过去所有梯度的平方。

对于第 $i$ 个参数 $\theta_i$，它维护一个累积量：

$$
G_{t,i}=\sum_{\tau=1}^{t}g_{\tau,i}^{2}
$$

其中：

| 符号 | 含义 |
|---|---|
| $g_{\tau,i}$ | 第 $\tau$ 步时第 $i$ 个参数的梯度 |
| $g_{\tau,i}^2$ | 梯度平方 |
| $G_{t,i}$ | 到第 $t$ 步为止，第 $i$ 个参数的历史梯度平方和 |

然后 AdaGrad 使用下面的更新公式：

$$
\theta_{t+1,i}
=
\theta_{t,i}
-
\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}
g_{t,i}
$$

其中：

| 符号 | 含义 |
|---|---|
| $\eta$ | 初始全局学习率 |
| $G_{t,i}$ | 第 $i$ 个参数的历史梯度平方累积 |
| $\epsilon$ | 防止除零的小常数 |
| $\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}$ | 第 $i$ 个参数的自适应学习率 |

---

# 三、AdaGrad 的标量形式

对于第 $i$ 个参数，AdaGrad 的标量更新为：

$$
G_{t,i}=G_{t-1,i}+g_{t,i}^2
$$

$$
\theta_{t+1,i}
=
\theta_{t,i}
-
\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}g_{t,i}
$$

可以看到，每个参数都有自己的累积项 $G_{t,i}$，因此也有自己的有效学习率：

$$
\eta_{t,i}^{\text{eff}}
=
\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}
$$

---

# 四、AdaGrad 的向量形式

设参数向量为：

$$
\theta_t =
\begin{bmatrix}
\theta_{t,1}\\
\theta_{t,2}\\
\vdots\\
\theta_{t,d}
\end{bmatrix}
$$

当前梯度为：

$$
g_t =
\nabla_\theta J(\theta_t)
=
\begin{bmatrix}
g_{t,1}\\
g_{t,2}\\
\vdots\\
g_{t,d}
\end{bmatrix}
$$

AdaGrad 累计梯度平方：

$$
G_t = G_{t-1} + g_t \odot g_t
$$

其中：

$$
g_t \odot g_t =
\begin{bmatrix}
g_{t,1}^2\\
g_{t,2}^2\\
\vdots\\
g_{t,d}^2
\end{bmatrix}
$$

$\odot$ 表示逐元素乘法。

参数更新为：

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{G_t}+\epsilon}
\odot g_t
$$

这里的除法、开方、乘法都是逐元素操作。

也就是：

$$
\frac{\eta}{\sqrt{G_t}+\epsilon}
=
\begin{bmatrix}
\frac{\eta}{\sqrt{G_{t,1}}+\epsilon}\\
\frac{\eta}{\sqrt{G_{t,2}}+\epsilon}\\
\vdots\\
\frac{\eta}{\sqrt{G_{t,d}}+\epsilon}
\end{bmatrix}
$$

因此 AdaGrad 的真正含义是：

$$
\boxed{\text{每个参数都有一个由历史梯度决定的独立学习率}}
$$

---

# 五、AdaGrad 的矩阵形式

在一些论文或理论推导中，AdaGrad 也会写成矩阵形式。

定义历史梯度外积累积矩阵：

$$
H_t=\sum_{\tau=1}^{t} g_\tau g_\tau^T
$$

完整形式的 AdaGrad 更新为：

$$
\theta_{t+1}
=
\theta_t
-
\eta H_t^{-\frac{1}{2}} g_t
$$

但是实际深度学习中通常不会使用完整矩阵 $H_t$。

如果参数维度是 $d$，那么 $H_t$ 是一个：

$$
d \times d
$$

的矩阵，存储和计算成本都非常高。

所以实际工程中一般使用对角近似：

$$
H_t \approx \operatorname{diag}(G_t)
$$

也就是只保留每个参数自己的梯度平方累积，不考虑参数之间的相关性。

于是得到常见 AdaGrad 公式：

$$
\theta_{t+1}
=
\theta_t
-
\eta \operatorname{diag}(G_t)^{-\frac{1}{2}} g_t
$$

等价于逐元素写法：

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{G_t}+\epsilon}
\odot g_t
$$

---

# 六、AdaGrad 的逐步计算流程

初始化参数：

$$
\theta_0
$$

初始化梯度平方累积项：

$$
G_0=0
$$

对于第 $t$ 次迭代：

## 1. 计算当前梯度

$$
g_t = \nabla_\theta J(\theta_t)
$$

## 2. 累积梯度平方

$$
G_t = G_{t-1} + g_t \odot g_t
$$

## 3. 计算自适应学习率

$$
\eta_t^{\text{adaptive}}
=
\frac{\eta}{\sqrt{G_t}+\epsilon}
$$

## 4. 更新参数

$$
\theta_{t+1}
=
\theta_t
-
\eta_t^{\text{adaptive}}
\odot g_t
$$

合并起来就是：

$$
\boxed{
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{G_{t-1}+g_t\odot g_t}+\epsilon}
\odot g_t
}
$$

---

# 七、用单个参数理解 AdaGrad

假设只有一个参数 $\theta$，损失函数为：

$$
J(\theta)
$$

第 $t$ 步梯度为：

$$
g_t = \frac{\partial J(\theta_t)}{\partial \theta_t}
$$

AdaGrad 维护：

$$
G_t = G_{t-1}+g_t^2
$$

更新：

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{G_t}+\epsilon}g_t
$$

如果某个参数过去梯度一直很大：

$$
G_t \uparrow
$$

那么：

$$
\sqrt{G_t} \uparrow
$$

所以：

$$
\frac{\eta}{\sqrt{G_t}+\epsilon} \downarrow
$$

该参数的学习率会越来越小。

如果某个参数过去梯度很小或者很少被更新：

$$
G_t \text{ 较小}
$$

那么：

$$
\frac{\eta}{\sqrt{G_t}+\epsilon}
$$

相对较大，它就能获得更大的有效学习率。

---

# 八、AdaGrad 为什么适合稀疏特征？

假设模型中有两个参数：

$$
\theta_1,\theta_2
$$

其中：

| 参数 | 特征出现频率 | 梯度情况 |
|---|---|---|
| $\theta_1$ | 高频特征 | 经常有梯度 |
| $\theta_2$ | 低频特征 | 很少有梯度 |

对于高频参数 $\theta_1$：

$$
G_{t,1}=\sum_{\tau=1}^{t}g_{\tau,1}^2
$$

因为它经常被更新，所以 $G_{t,1}$ 增长很快。

于是：

$$
\frac{\eta}{\sqrt{G_{t,1}}+\epsilon}
$$

会变小。

对于低频参数 $\theta_2$：

$$
G_{t,2}=\sum_{\tau=1}^{t}g_{\tau,2}^2
$$

因为它很少出现，所以 $G_{t,2}$ 增长慢。

于是：

$$
\frac{\eta}{\sqrt{G_{t,2}}+\epsilon}
$$

相对较大。

因此：

$$
\boxed{\text{AdaGrad 会自动降低高频参数的学习率，提高低频参数的相对学习率}}
$$

这也是 AdaGrad 早期在 NLP、推荐系统、稀疏特征学习中很受欢迎的原因。

---

# 九、AdaGrad 的几何直觉

SGD 的更新方向为：

$$
-\eta g_t
$$

它相当于在所有维度上使用同样的步长缩放。

AdaGrad 的更新方向为：

$$
-\frac{\eta}{\sqrt{G_t}+\epsilon}\odot g_t
$$

也就是说，每个维度的梯度都会被历史梯度平方和重新缩放。

如果某个方向上梯度长期很大，说明这个方向比较“陡峭”，AdaGrad 会缩小这个方向的步长。

如果某个方向上梯度长期很小，说明这个方向比较“平缓”或者很少被访问，AdaGrad 会保留较大的步长。

所以 AdaGrad 可以看成是在做一种坐标级别的缩放：

$$
\boxed{\text{陡峭方向走小步，平缓方向走大步}}
$$

---

# 十、AdaGrad 和 SGD 的对比

| 维度 | SGD | AdaGrad |
|---|---|---|
| 学习率 | 所有参数共享同一个 $\eta$ | 每个参数有自己的有效学习率 |
| 是否使用历史梯度 | 不使用 | 使用历史梯度平方和 |
| 更新公式 | $\theta_{t+1}=\theta_t-\eta g_t$ | $\theta_{t+1}=\theta_t-\frac{\eta}{\sqrt{G_t}+\epsilon}\odot g_t$ |
| 稀疏特征 | 表现一般 | 表现较好 |
| 学习率变化 | 固定或手动衰减 | 自动单调衰减 |
| 缺点 | 学习率难调 | 后期学习率可能过小 |

---

# 十一、AdaGrad 和 Momentum 的区别

Momentum 的核心是累积梯度方向：

$$
v_t = \beta v_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta v_t
$$

它关注的是：

$$
\boxed{\text{梯度方向的一阶动量}}
$$

AdaGrad 的核心是累积梯度平方：

$$
G_t = G_{t-1}+g_t\odot g_t
$$

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{G_t}+\epsilon}
\odot g_t
$$

它关注的是：

$$
\boxed{\text{梯度幅度的历史平方累积}}
$$

| 优化器 | 关注点 | 作用 |
|---|---|---|
| SGD | 当前梯度 | 沿当前负梯度方向更新 |
| Momentum | 历史梯度方向 | 增强稳定方向，抑制震荡 |
| AdaGrad | 历史梯度平方大小 | 为每个参数调整学习率 |

一句话总结：

$$
\boxed{\text{Momentum 解决方向震荡问题，AdaGrad 解决不同参数学习率不均衡问题}}
$$

---

# 十二、AdaGrad 的底层数学含义

AdaGrad 可以从“预条件梯度下降”的角度理解。

普通梯度下降：

$$
\theta_{t+1}
=
\theta_t
-
\eta g_t
$$

可以看成：

$$
\theta_{t+1}
=
\theta_t
-
\eta I g_t
$$

其中 $I$ 是单位矩阵。

AdaGrad 将单位矩阵 $I$ 替换成一个自适应缩放矩阵：

$$
D_t^{-1/2}
$$

其中：

$$
D_t = \operatorname{diag}(G_t)
$$

于是：

$$
\theta_{t+1}
=
\theta_t
-
\eta D_t^{-1/2}g_t
$$

因为：

$$
D_t^{-1/2}
=
\operatorname{diag}
\left(
\frac{1}{\sqrt{G_{t,1}}},
\frac{1}{\sqrt{G_{t,2}}},
\dots,
\frac{1}{\sqrt{G_{t,d}}}
\right)
$$

所以 AdaGrad 本质上是在梯度方向前面乘了一个自适应预条件矩阵：

$$
\boxed{\text{AdaGrad = 带有历史梯度平方归一化的预条件梯度下降}}
$$

---

# 十三、为什么使用梯度平方？

AdaGrad 不直接累积梯度：

$$
\sum_{\tau=1}^{t}g_\tau
$$

而是累积梯度平方：

$$
\sum_{\tau=1}^{t}g_\tau^2
$$

原因有几个。

## 1. 避免正负梯度抵消

如果直接累积梯度：

$$
g_1 + g_2 + \cdots + g_t
$$

正负方向的梯度可能相互抵消。

例如：

$$
g_1=10,\quad g_2=-10
$$

那么：

$$
g_1+g_2=0
$$

但这并不代表这个参数没有经历过大的梯度。

使用平方后：

$$
g_1^2+g_2^2=100+100=200
$$

可以真实反映这个参数历史上经历过的梯度强度。

## 2. 衡量梯度尺度

梯度平方可以看成梯度幅度的度量：

$$
g_t^2 \ge 0
$$

因此累积量：

$$
G_t=\sum_{\tau=1}^{t}g_\tau^2
$$

会持续记录某个参数历史梯度的整体大小。

## 3. 为学习率归一化提供尺度

AdaGrad 用：

$$
\sqrt{G_t}
$$

作为分母，相当于用历史梯度的 RMS 尺度来归一化当前梯度。

---

# 十四、为什么分母是 $\sqrt{G_t}$？

AdaGrad 使用：

$$
\frac{g_t}{\sqrt{G_t}+\epsilon}
$$

而不是：

$$
\frac{g_t}{G_t+\epsilon}
$$

主要是为了保持量纲和尺度合理。

因为：

$$
G_t = \sum_{\tau=1}^{t}g_\tau^2
$$

它的量纲相当于“梯度的平方”。

取平方根后：

$$
\sqrt{G_t}
$$

量纲才和梯度 $g_t$ 一致。

所以：

$$
\frac{g_t}{\sqrt{G_t}}
$$

是一个合理的归一化形式。

如果直接除以 $G_t$，学习率会衰减得过快。

---

# 十五、为什么需要 $\epsilon$？

AdaGrad 更新公式中有 $\epsilon$：

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{G_t}+\epsilon}
\odot g_t
$$

$\epsilon$ 的作用主要有两个。

## 1. 防止除零

一开始：

$$
G_0=0
$$

如果某个参数还没有梯度，则：

$$
\sqrt{G_t}=0
$$

如果没有 $\epsilon$，会出现：

$$
\frac{1}{0}
$$

## 2. 提高数值稳定性

在浮点计算中，即使 $G_t$ 非常小，也可能导致更新步长非常大。

加入 $\epsilon$ 可以避免：

$$
\frac{\eta}{\sqrt{G_t}}
$$

变得过大。

常见取值：

$$
\epsilon=10^{-8}
$$

---

# 十六、AdaGrad 的学习率为什么会越来越小？

因为：

$$
G_t = G_{t-1}+g_t\odot g_t
$$

而：

$$
g_t\odot g_t \ge 0
$$

所以：

$$
G_t \ge G_{t-1}
$$

也就是说，$G_t$ 是单调不减的。

因此：

$$
\sqrt{G_t}+\epsilon
$$

也是单调不减的。

于是有效学习率：

$$
\eta_{t,i}^{\text{eff}}
=
\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}
$$

是单调不增的。

也就是：

$$
\boxed{\text{AdaGrad 的每个参数学习率都会随着训练进行不断减小}}
$$

这既是 AdaGrad 的优点，也是它的主要缺点。

---

# 十七、AdaGrad 的主要优点

## 1. 自适应学习率

AdaGrad 不需要所有参数共享完全相同的更新尺度，而是：

$$
\eta_{t,i}^{\text{eff}}
=
\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}
$$

每个参数都有自己的有效学习率。

## 2. 适合稀疏特征

对于稀疏参数，历史梯度平方累积较小，因此学习率相对较大。

这使得 AdaGrad 很适合：

| 场景 | 原因 |
|---|---|
| NLP | 词频差异大 |
| 推荐系统 | 用户、物品、类别特征稀疏 |
| Embedding | 大量稀疏参数 |
| 线性模型 + 稀疏特征 | 高频和低频特征差异明显 |

## 3. 对学习率不那么敏感

因为 AdaGrad 会自动衰减学习率，所以相比 SGD，它对初始学习率有一定缓冲能力。

## 4. 能抑制高频参数过度更新

高频参数的 $G_{t,i}$ 增长更快，因此更新步长会自动变小。

---

# 十八、AdaGrad 的主要缺点

## 1. 学习率会持续衰减

由于：

$$
G_t=\sum_{\tau=1}^{t}g_\tau^2
$$

随着训练不断进行，$G_t$ 会越来越大。

所以有效学习率：

$$
\frac{\eta}{\sqrt{G_t}+\epsilon}
$$

会越来越小。

后期可能出现：

$$
\eta_{t,i}^{\text{eff}} \approx 0
$$

导致参数几乎不再更新。

## 2. 不适合非常长时间训练的深层网络

对于大型深度神经网络，训练步数往往很多。

如果 AdaGrad 一直累积所有历史梯度平方，那么后期学习率可能衰减过度，导致模型提前停滞。

## 3. 历史梯度没有遗忘机制

AdaGrad 对所有历史梯度一视同仁：

$$
G_t=g_1^2+g_2^2+\cdots+g_t^2
$$

早期很大的梯度会永久影响后续学习率。

这也是 RMSProp 和 Adam 后来改进的方向：它们引入指数滑动平均，让历史梯度有衰减权重。

---

# 十九、AdaGrad、RMSProp、Adam 的关系

AdaGrad：

$$
G_t=G_{t-1}+g_t^2
$$

它是简单累加，历史永不遗忘。

RMSProp：

$$
s_t=\rho s_{t-1}+(1-\rho)g_t^2
$$

它使用梯度平方的指数滑动平均。

Adam：

$$
m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2
$$

Adam 同时维护：

| 项 | 含义 |
|---|---|
| $m_t$ | 一阶动量，类似 Momentum |
| $v_t$ | 二阶动量，类似 RMSProp |

所以可以粗略理解为：

$$
\boxed{\text{Adam = Momentum + RMSProp 思想的结合}}
$$

而：

$$
\boxed{\text{RMSProp 是对 AdaGrad 学习率过快衰减问题的改进}}
$$

---

# 二十、AdaGrad 的 PyTorch 实现

PyTorch 中使用：

```python
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(10, 1)

optimizer = optim.Adagrad(
    model.parameters(),
    lr=0.01,
    eps=1e-10,
    weight_decay=0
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

核心参数：

| 参数 | 含义 |
|---|---|
| `lr` | 初始学习率 $\eta$ |
| `eps` | 数值稳定项 $\epsilon$ |
| `weight_decay` | 权重衰减 |
| `lr_decay` | 学习率衰减项 |
| `initial_accumulator_value` | 初始梯度平方累积值 |

PyTorch 中 AdaGrad 大致对应：

$$
\text{state\_sum}_t
=
\text{state\_sum}_{t-1}
+
g_t^2
$$

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{\text{state\_sum}_t}+\epsilon}
g_t
$$

---

# 二十一、手写一个简化版 AdaGrad

下面是一个便于理解的手写实现：

```python
import torch

class SimpleAdaGrad:
    def __init__(self, params, lr=0.01, eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.eps = eps
        self.state_sum = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue

                grad = p.grad

                self.state_sum[i] += grad * grad

                adjusted_lr = self.lr / (torch.sqrt(self.state_sum[i]) + self.eps)

                p -= adjusted_lr * grad
```

使用方式：

```python
model = torch.nn.Linear(10, 1)
optimizer = SimpleAdaGrad(model.parameters(), lr=0.01)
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

---

# 二十二、数值例子：理解 AdaGrad 如何缩小学习率

假设某个参数初始为：

$$
\theta_0=1.0
$$

学习率：

$$
\eta=0.1
$$

忽略 $\epsilon$。

第 1 步梯度：

$$
g_1=2
$$

累积平方梯度：

$$
G_1=0+2^2=4
$$

有效学习率：

$$
\eta_1^{\text{eff}}=\frac{0.1}{\sqrt{4}}=0.05
$$

参数更新：

$$
\theta_1=1.0-0.05 \times 2=0.9
$$

第 2 步梯度：

$$
g_2=2
$$

累积平方梯度：

$$
G_2=4+2^2=8
$$

有效学习率：

$$
\eta_2^{\text{eff}}=\frac{0.1}{\sqrt{8}}\approx 0.0354
$$

参数更新：

$$
\theta_2=0.9-0.0354 \times 2=0.8292
$$

第 3 步梯度：

$$
g_3=2
$$

累积平方梯度：

$$
G_3=8+2^2=12
$$

有效学习率：

$$
\eta_3^{\text{eff}}=\frac{0.1}{\sqrt{12}}\approx 0.0289
$$

可以看到，即使梯度始终是 2，AdaGrad 的有效学习率也在不断变小：

$$
0.05 \rightarrow 0.0354 \rightarrow 0.0289
$$

这说明 AdaGrad 会逐渐减小经常产生大梯度参数的更新幅度。

---

# 二十三、AdaGrad 的计算图理解

对于一个参数 $\theta_i$，AdaGrad 的更新路径是：

$$
\theta_i
\rightarrow
J(\theta)
\rightarrow
g_{t,i}
\rightarrow
g_{t,i}^2
\rightarrow
G_{t,i}
\rightarrow
\frac{1}{\sqrt{G_{t,i}}+\epsilon}
\rightarrow
\Delta \theta_{t,i}
$$

其中更新量为：

$$
\Delta \theta_{t,i}
=
-
\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}g_{t,i}
$$

所以 AdaGrad 的更新不是只看当前梯度，而是同时看：

$$
\boxed{\text{当前梯度 } g_{t,i}+\text{历史梯度强度 } G_{t,i}}
$$

---

# 二十四、AdaGrad 是否改变梯度方向？

SGD 更新方向是：

$$
-g_t
$$

AdaGrad 更新方向是：

$$
-\frac{1}{\sqrt{G_t}+\epsilon}\odot g_t
$$

这不是简单地乘一个标量，而是每个维度乘不同的系数。

所以 AdaGrad 通常会改变整体更新方向。

例如：

$$
g_t=
\begin{bmatrix}
10\\
1
\end{bmatrix}
$$

如果：

$$
G_t=
\begin{bmatrix}
100\\
1
\end{bmatrix}
$$

那么归一化后：

$$
\frac{g_t}{\sqrt{G_t}}
=
\begin{bmatrix}
10/10\\
1/1
\end{bmatrix}
=
\begin{bmatrix}
1\\
1
\end{bmatrix}
$$

原始梯度方向是：

$$
[10,1]
$$

AdaGrad 缩放后的方向变成：

$$
[1,1]
$$

因此 AdaGrad 不只是改变步长，也会改变参数空间中的实际更新方向。

---

# 二十五、AdaGrad 的面试高频问题

## 1. AdaGrad 的核心思想是什么？

AdaGrad 为每个参数维护历史梯度平方和，根据该值自适应调整学习率。历史梯度越大，学习率越小；历史梯度越小，学习率越大。

公式为：

$$
G_t=G_{t-1}+g_t\odot g_t
$$

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{G_t}+\epsilon}
\odot g_t
$$

## 2. AdaGrad 为什么适合稀疏特征？

稀疏特征对应的参数很少被更新，因此其历史梯度平方累积 $G_{t,i}$ 较小，有效学习率较大。

高频特征对应参数经常被更新，$G_{t,i}$ 较大，有效学习率较小。

所以 AdaGrad 能自动平衡高频参数和低频参数的更新。

## 3. AdaGrad 最大的问题是什么？

最大问题是学习率会单调衰减。

因为：

$$
G_t=\sum_{\tau=1}^{t}g_\tau^2
$$

随着训练进行，$G_t$ 不断增大，导致：

$$
\frac{\eta}{\sqrt{G_t}+\epsilon}
$$

越来越小。

后期可能小到几乎无法继续学习。

## 4. AdaGrad 和 SGD 有什么区别？

SGD 使用统一学习率：

$$
\theta_{t+1}=\theta_t-\eta g_t
$$

AdaGrad 使用参数级别的自适应学习率：

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{G_t}+\epsilon}
\odot g_t
$$

SGD 只依赖当前梯度，AdaGrad 还依赖历史梯度平方累积。

## 5. AdaGrad 和 Adam 有什么关系？

AdaGrad 使用所有历史梯度平方的累积：

$$
G_t=G_{t-1}+g_t^2
$$

Adam 使用梯度平方的指数滑动平均：

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

并且 Adam 还加入一阶动量：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

所以 Adam 可以看成结合了 Momentum 和 RMSProp 思想，而 RMSProp 又可以看成是对 AdaGrad 学习率持续衰减问题的改进。

---

# 二十六、一页速记版

| 项目 | AdaGrad |
|---|---|
| 全称 | Adaptive Gradient Algorithm |
| 核心思想 | 每个参数使用独立自适应学习率 |
| 累积量 | 历史梯度平方和 |
| 累积公式 | $G_t=G_{t-1}+g_t\odot g_t$ |
| 更新公式 | $\theta_{t+1}=\theta_t-\frac{\eta}{\sqrt{G_t}+\epsilon}\odot g_t$ |
| 高频参数 | $G_t$ 增长快，学习率变小 |
| 低频参数 | $G_t$ 增长慢，学习率相对较大 |
| 优点 | 适合稀疏特征，自适应学习率 |
| 缺点 | 学习率持续衰减，后期可能停止学习 |
| 改进方向 | RMSProp、Adam |
| PyTorch | `torch.optim.Adagrad` |

---

# 二十七、核心总结

AdaGrad 的本质可以概括为：

$$
\boxed{\text{AdaGrad 通过累积历史梯度平方，为每个参数自动调整学习率}}
$$

它的核心公式是：

$$
G_t=G_{t-1}+g_t\odot g_t
$$

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{G_t}+\epsilon}
\odot g_t
$$

直观理解：

$$
\boxed{\text{经常更新、梯度大的参数，学习率逐渐变小}}
$$

$$
\boxed{\text{很少更新、梯度小的参数，保留相对较大的学习率}}
$$

因此 AdaGrad 特别适合稀疏特征场景，例如 NLP、推荐系统和 Embedding 学习。

但它的致命问题是：

$$
\boxed{\text{历史梯度平方不断累积，导致学习率持续减小，后期可能无法有效训练}}
$$

这也直接推动了 RMSProp 和 Adam 等优化器的发展。


