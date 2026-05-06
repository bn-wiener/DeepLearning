# RMSprop 优化器详细解析

## 一、RMSprop 要解决什么问题？

在普通 SGD 中，参数更新为：

$$
\theta_{t+1} = \theta_t - \eta g_t
$$

其中：

$$
g_t = \nabla_\theta J(\theta_t)
$$

| 符号 | 含义 |
|---|---|
| $\theta_t$ | 第 $t$ 步的模型参数 |
| $J(\theta)$ | 损失函数 |
| $g_t$ | 当前梯度 |
| $\eta$ | 全局学习率 |

SGD 的问题是：**所有参数共用同一个学习率**。

但是在深度学习中，不同参数的梯度尺度可能差异很大。

例如某些参数梯度经常很大：

$$
g_{t,i}^2 \gg 1
$$

另一些参数梯度经常很小：

$$
g_{t,j}^2 \ll 1
$$

如果统一使用同一个学习率：

$$
\theta_{t+1,i} = \theta_{t,i} - \eta g_{t,i}
$$

可能会出现：

| 情况 | 问题 |
|---|---|
| 梯度大的方向 | 更新过猛，loss 震荡 |
| 梯度小的方向 | 更新太慢，收敛困难 |
| 非凸损失曲面 | 在陡峭方向来回震荡，在平缓方向前进缓慢 |

RMSprop 的核心目标是：

> 根据每个参数历史梯度平方的大小，自适应调整每个参数的学习率。

---

## 二、RMSprop 的核心思想

RMSprop 的全称通常理解为：

$$
\text{Root Mean Square Propagation}
$$

也就是根据梯度平方的滑动平均，即 Root Mean Square，来缩放当前梯度。

它维护一个变量：

$$
v_t
$$

用于记录历史梯度平方的指数加权平均：

$$
v_t = \rho v_{t-1} + (1 - \rho) g_t^2
$$

然后用它来缩放梯度：

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{v_t} + \epsilon} g_t
$$

这就是 RMSprop 的核心公式。

---

## 三、RMSprop 的完整公式

### 1. 当前梯度

给定损失函数：

$$
J(\theta)
$$

在第 $t$ 步，计算梯度：

$$
g_t = \nabla_\theta J(\theta_t)
$$

如果参数是向量：

$$
\theta_t =
\begin{bmatrix}
\theta_{t,1} \\
\theta_{t,2} \\
\cdots \\
\theta_{t,d}
\end{bmatrix}
$$

那么梯度也是向量：

$$
g_t =
\begin{bmatrix}
g_{t,1} \\
g_{t,2} \\
\cdots \\
g_{t,d}
\end{bmatrix}
$$

其中：

$$
g_{t,i}
=
\frac{\partial J(\theta_t)}{\partial \theta_{t,i}}
$$

### 2. 梯度平方

RMSprop 不直接累积梯度，而是累积梯度平方：

$$
g_t^2
$$

这是逐元素平方：

$$
g_t^2 =
\begin{bmatrix}
g_{t,1}^2 \\
g_{t,2}^2 \\
\cdots \\
g_{t,d}^2
\end{bmatrix}
$$

注意：

$$
g_t^2 \neq g_t^\top g_t
$$

这里不是向量内积，而是逐元素平方。

也就是说：

$$
(g_t^2)_i = g_{t,i}^2
$$

### 3. 历史梯度平方的指数滑动平均

RMSprop 使用：

$$
v_t = \rho v_{t-1} + (1-\rho) g_t^2
$$

其中：

| 符号 | 含义 |
|---|---|
| $v_t$ | 第 $t$ 步的梯度平方滑动平均 |
| $\rho$ | 衰减系数，通常取 $0.9$ 或 $0.99$ |
| $g_t^2$ | 当前梯度平方 |
| $v_{t-1}$ | 上一步的梯度平方滑动平均 |

逐元素写法为：

$$
v_{t,i}
=
\rho v_{t-1,i}
+
(1-\rho) g_{t,i}^2
$$

也就是说，每个参数都有自己的历史梯度平方统计量。

### 4. 参数更新公式

RMSprop 的最终更新为：

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{v_t} + \epsilon} \odot g_t
$$

其中：

| 符号 | 含义 |
|---|---|
| $\eta$ | 基础学习率 |
| $\sqrt{v_t}$ | 历史梯度平方均值的平方根 |
| $\epsilon$ | 防止除零的小常数 |
| $\odot$ | 逐元素乘法 |

逐元素展开：

$$
\theta_{t+1,i}
=
\theta_{t,i}
-
\frac{\eta}{\sqrt{v_{t,i}} + \epsilon} g_{t,i}
$$

可以把：

$$
\eta_{t,i}
=
\frac{\eta}{\sqrt{v_{t,i}} + \epsilon}
$$

理解为第 $i$ 个参数在第 $t$ 步的自适应学习率。

于是更新公式变成：

$$
\theta_{t+1,i}
=
\theta_{t,i}
-
\eta_{t,i} g_{t,i}
$$

---

## 四、RMSprop 的底层数学含义

RMSprop 的关键在于分母：

$$
\sqrt{v_t} + \epsilon
$$

其中：

$$
v_t = \rho v_{t-1} + (1-\rho)g_t^2
$$

因为 $v_t$ 是历史梯度平方的指数滑动平均，所以：

$$
\sqrt{v_t}
$$

可以看作当前参数维度上的历史梯度 RMS，即均方根大小。

### 1. 梯度长期较大的参数

如果某个参数 $\theta_i$ 的梯度长期较大：

$$
g_{t,i}^2 \text{ 较大}
$$

那么：

$$
v_{t,i} \text{ 较大}
$$

因此：

$$
\sqrt{v_{t,i}} + \epsilon \text{ 较大}
$$

自适应学习率：

$$
\eta_{t,i}
=
\frac{\eta}{\sqrt{v_{t,i}}+\epsilon}
$$

会变小。

所以该参数更新幅度被压缩：

$$
\Delta \theta_{t,i}
=
-
\frac{\eta}{\sqrt{v_{t,i}}+\epsilon}g_{t,i}
$$

这可以减少在陡峭方向上的震荡。

### 2. 梯度长期较小的参数

如果某个参数 $\theta_j$ 的梯度长期较小：

$$
g_{t,j}^2 \text{ 较小}
$$

那么：

$$
v_{t,j} \text{ 较小}
$$

于是：

$$
\sqrt{v_{t,j}}+\epsilon \text{ 较小}
$$

自适应学习率：

$$
\eta_{t,j}
=
\frac{\eta}{\sqrt{v_{t,j}}+\epsilon}
$$

会相对变大。

所以该参数不会因为梯度小而完全更新缓慢。

---

## 五、为什么要用梯度平方？

RMSprop 使用的是：

$$
g_t^2
$$

而不是：

$$
g_t
$$

原因有几个。

### 1. 梯度有正负，直接平均会抵消

假设某个参数的梯度在几个 step 中为：

$$
1, -1, 1, -1
$$

如果直接平均梯度：

$$
\frac{1 + (-1) + 1 + (-1)}{4} = 0
$$

会误以为这个方向梯度很小。

但实际上，这个方向梯度幅度一直很大，只是方向在震荡。

所以 RMSprop 使用平方：

$$
1^2, (-1)^2, 1^2, (-1)^2
$$

得到：

$$
1, 1, 1, 1
$$

这样可以正确反映梯度幅度。

### 2. 梯度平方表示能量或尺度

$$
g_{t,i}^2
$$

反映的是第 $i$ 个参数当前梯度的强度。

通过对它做滑动平均：

$$
v_{t,i}
=
\rho v_{t-1,i}
+
(1-\rho)g_{t,i}^2
$$

RMSprop 得到的是该维度上梯度尺度的估计。

### 3. 再开平方恢复量纲

因为 $v_t$ 是梯度平方的平均：

$$
v_t \approx E[g_t^2]
$$

如果直接用 $v_t$ 缩放梯度，量纲会偏大。

所以 RMSprop 使用：

$$
\sqrt{v_t}
$$

于是：

$$
\sqrt{E[g_t^2]}
$$

就是 RMS，也就是均方根。

这与梯度本身的量纲一致。

---

## 六、指数滑动平均的展开形式

RMSprop 的核心状态变量是：

$$
v_t = \rho v_{t-1} + (1-\rho)g_t^2
$$

如果继续展开：

$$
v_t
=
\rho
\left[
\rho v_{t-2} + (1-\rho)g_{t-1}^2
\right]
+
(1-\rho)g_t^2
$$

得到：

$$
v_t
=
\rho^2 v_{t-2}
+
\rho(1-\rho)g_{t-1}^2
+
(1-\rho)g_t^2
$$

继续展开到初始时刻，如果 $v_0 = 0$，则：

$$
v_t
=
(1-\rho)
\sum_{k=1}^{t}
\rho^{t-k} g_k^2
$$

这说明 RMSprop 并不是简单平均，而是对历史梯度平方做指数加权。

越靠近当前的梯度，权重越大。

例如：

$$
g_t^2 \text{ 的权重是 } 1-\rho
$$

$$
g_{t-1}^2 \text{ 的权重是 } \rho(1-\rho)
$$

$$
g_{t-2}^2 \text{ 的权重是 } \rho^2(1-\rho)
$$

因此历史越久，影响越小。

---

## 七、$\rho$ 的作用

$$
v_t = \rho v_{t-1} + (1-\rho)g_t^2
$$

这里的 $\rho$ 控制历史信息保留程度。

### 1. $\rho$ 较大

例如：

$$
\rho = 0.99
$$

则：

$$
v_t = 0.99v_{t-1} + 0.01g_t^2
$$

当前梯度平方只占 $1\%$，历史信息占 $99\%$。

| 特点 | 说明 |
|---|---|
| 平滑性强 | 不容易被单次梯度波动影响 |
| 适合噪声大场景 | mini-batch 梯度噪声较大时较稳 |
| 反应慢 | 当梯度尺度发生变化时适应较慢 |

### 2. $\rho$ 较小

例如：

$$
\rho = 0.9
$$

则：

$$
v_t = 0.9v_{t-1} + 0.1g_t^2
$$

当前梯度平方占 $10\%$。

| 特点 | 说明 |
|---|---|
| 响应更快 | 能更快适应当前梯度变化 |
| 平滑性弱 | 更容易受 mini-batch 噪声影响 |
| 更新更灵敏 | 学习率调整更快 |

### 3. 有效记忆长度

指数滑动平均的有效记忆长度大约为：

$$
\frac{1}{1-\rho}
$$

| $\rho$ | 有效记忆长度 |
|---|---|
| $0.9$ | 约 $10$ 步 |
| $0.99$ | 约 $100$ 步 |
| $0.999$ | 约 $1000$ 步 |

所以 $\rho$ 越大，RMSprop 记得越久。

---

## 八、$\epsilon$ 的作用

RMSprop 更新公式为：

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{v_t}+\epsilon}g_t
$$

其中 $\epsilon$ 是一个很小的正数，例如：

$$
10^{-8}
$$

它有两个作用。

### 1. 防止除零

如果某些参数早期梯度非常小：

$$
v_{t,i} \approx 0
$$

那么：

$$
\sqrt{v_{t,i}} \approx 0
$$

如果没有 $\epsilon$，分母可能为 0：

$$
\frac{\eta}{\sqrt{v_{t,i}}}
$$

会导致数值错误。

加入 $\epsilon$ 后：

$$
\frac{\eta}{\sqrt{v_{t,i}}+\epsilon}
$$

可以避免除零。

### 2. 提高数值稳定性

在浮点计算中，即使分母不为 0，也可能非常小。

此时：

$$
\frac{\eta}{\sqrt{v_{t,i}}}
$$

可能变得极大，导致参数更新爆炸。

加入 $\epsilon$ 后，可以限制这种极端情况。

---

## 九、RMSprop 与 AdaGrad 的关系

RMSprop 可以看作对 AdaGrad 的改进。

### 1. AdaGrad 的更新

AdaGrad 累积所有历史梯度平方：

$$
G_t = G_{t-1} + g_t^2
$$

更新公式：

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{G_t}+\epsilon}g_t
$$

因为：

$$
G_t = \sum_{k=1}^{t} g_k^2
$$

所以 $G_t$ 会随着训练不断增大。

### 2. AdaGrad 的问题

由于：

$$
G_t
$$

单调递增，所以：

$$
\sqrt{G_t}
$$

也会越来越大。

于是有效学习率：

$$
\eta_{t,i}
=
\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}
$$

会越来越小。

训练后期可能出现：

$$
\eta_{t,i} \approx 0
$$

导致参数几乎不再更新。

### 3. RMSprop 的改进

RMSprop 不累积全部历史梯度平方，而是使用指数滑动平均：

$$
v_t = \rho v_{t-1} + (1-\rho)g_t^2
$$

这样历史梯度的影响会逐渐衰减。

所以 RMSprop 的分母不会像 AdaGrad 那样持续无界增长。

### 4. 对比总结

| 优化器 | 梯度平方统计方式 | 问题 | 改进点 |
|---|---|---|---|
| AdaGrad | 所有历史梯度平方累加 | 学习率持续衰减，后期过小 | 适合稀疏特征 |
| RMSprop | 梯度平方指数滑动平均 | 仍无动量一阶项 | 适合非平稳目标和深度网络 |

---

## 十、RMSprop 与 Momentum 的关系

Momentum 的核心是累积梯度的一阶动量：

$$
m_t = \beta m_{t-1} + (1-\beta)g_t
$$

更新为：

$$
\theta_{t+1}
=
\theta_t
-
\eta m_t
$$

Momentum 关心的是：

$$
g_t
$$

也就是梯度方向本身。

RMSprop 关心的是：

$$
g_t^2
$$

也就是梯度幅度本身。

| 方法 | 统计量 | 作用 |
|---|---|---|
| Momentum | 梯度的一阶滑动平均 $m_t$ | 平滑更新方向，加速一致方向 |
| RMSprop | 梯度平方的二阶滑动平均 $v_t$ | 缩放每个参数的学习率 |
| Adam | 同时使用 $m_t$ 和 $v_t$ | 结合 Momentum 和 RMSprop |

所以可以简单理解为：

$$
\text{Adam} \approx \text{Momentum} + \text{RMSprop}
$$

---

## 十一、RMSprop 与 Adam 的关系

Adam 使用两个状态变量。

一阶动量：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t
$$

二阶动量：

$$
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2
$$

其中，第二个公式本质上就是 RMSprop 的思想。

Adam 还会做偏差修正：

$$
\hat{m}_t =
\frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t =
\frac{v_t}{1-\beta_2^t}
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

| 优化器 | 一阶动量 | 二阶动量 | 偏差修正 |
|---|---|---|---|
| RMSprop | 通常没有 | 有 | 通常没有 |
| Adam | 有 | 有 | 有 |

---

## 十二、RMSprop 的矩阵/张量形式

在神经网络中，参数通常不是单个向量，而是矩阵或高维张量。

例如全连接层权重：

$$
W \in \mathbb{R}^{m \times n}
$$

损失函数对权重的梯度为：

$$
G_t = \nabla_W J(W_t)
$$

其中：

$$
G_t \in \mathbb{R}^{m \times n}
$$

RMSprop 对每个元素独立维护二阶统计量：

$$
V_t = \rho V_{t-1} + (1-\rho)G_t \odot G_t
$$

其中：

$$
G_t \odot G_t
$$

表示逐元素平方。

更新为：

$$
W_{t+1}
=
W_t
-
\eta
\frac{G_t}{\sqrt{V_t}+\epsilon}
$$

这里的除法也是逐元素除法。

逐元素展开：

$$
W_{t+1,ij}
=
W_{t,ij}
-
\eta
\frac{G_{t,ij}}{\sqrt{V_{t,ij}}+\epsilon}
$$

所以 RMSprop 并不是给整个矩阵一个统一缩放，而是给矩阵中每个权重元素独立调整学习率。

---

## 十三、RMSprop 的算法流程

给定：

$$
\theta_0
$$

初始化：

$$
v_0 = 0
$$

对于每一步 $t=1,2,\dots$：

### Step 1：计算梯度

$$
g_t = \nabla_\theta J(\theta_t)
$$

### Step 2：更新梯度平方滑动平均

$$
v_t = \rho v_{t-1} + (1-\rho)g_t^2
$$

### Step 3：计算自适应缩放后的梯度

$$
\tilde{g}_t
=
\frac{g_t}{\sqrt{v_t}+\epsilon}
$$

### Step 4：更新参数

$$
\theta_{t+1}
=
\theta_t
-
\eta \tilde{g}_t
$$

也就是：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{g_t}{\sqrt{v_t}+\epsilon}
$$

---

## 十四、一个一维数值例子

假设只有一个参数 $\theta$，学习率：

$$
\eta = 0.1
$$

衰减系数：

$$
\rho = 0.9
$$

稳定项：

$$
\epsilon = 10^{-8}
$$

初始：

$$
v_0 = 0
$$

假设第一步梯度：

$$
g_1 = 2
$$

那么：

$$
v_1 = 0.9 \cdot 0 + 0.1 \cdot 2^2
$$

$$
v_1 = 0.4
$$

参数更新量：

$$
\Delta \theta_1
=
-
\frac{0.1}{\sqrt{0.4}+10^{-8}} \cdot 2
$$

因为：

$$
\sqrt{0.4} \approx 0.632
$$

所以：

$$
\Delta \theta_1
\approx
-
\frac{0.1}{0.632} \cdot 2
$$

$$
\Delta \theta_1
\approx
-0.316
$$

第二步如果梯度仍然是：

$$
g_2 = 2
$$

那么：

$$
v_2
=
0.9 \cdot 0.4 + 0.1 \cdot 4
$$

$$
v_2 = 0.36 + 0.4 = 0.76
$$

此时：

$$
\sqrt{v_2} = \sqrt{0.76} \approx 0.872
$$

更新量：

$$
\Delta \theta_2
=
-
\frac{0.1}{0.872} \cdot 2
$$

$$
\Delta \theta_2 \approx -0.229
$$

可以看到，因为 RMSprop 逐渐意识到这个方向梯度比较大，所以更新幅度从约 $0.316$ 变成了 $0.229$。

这就是自适应缩放的效果。

---

## 十五、RMSprop 为什么适合非凸优化？

深度神经网络的损失曲面通常不是简单的凸函数，而是高维非凸曲面。

某些方向很陡：

$$
\left|\frac{\partial J}{\partial \theta_i}\right| \text{ 很大}
$$

某些方向很平：

$$
\left|\frac{\partial J}{\partial \theta_j}\right| \text{ 很小}
$$

SGD 在这种情况下容易出现：

$$
\text{陡峭方向震荡，平缓方向前进慢}
$$

RMSprop 对陡峭方向自动降低学习率：

$$
v_{t,i} \uparrow
\Rightarrow
\eta_{t,i} \downarrow
$$

对平缓方向保持较大的相对学习率：

$$
v_{t,j} \downarrow
\Rightarrow
\eta_{t,j} \uparrow
$$

因此它可以更稳定地穿过狭长峡谷状的损失曲面。

---

## 十六、从预条件梯度的角度理解 RMSprop

普通 SGD 更新为：

$$
\theta_{t+1}
=
\theta_t
-
\eta g_t
$$

RMSprop 可以写成：

$$
\theta_{t+1}
=
\theta_t
-
\eta D_t^{-1} g_t
$$

其中：

$$
D_t = \operatorname{diag}(\sqrt{v_t}+\epsilon)
$$

因此：

$$
D_t^{-1}
=
\operatorname{diag}
\left(
\frac{1}{\sqrt{v_{t,1}}+\epsilon},
\frac{1}{\sqrt{v_{t,2}}+\epsilon},
\cdots,
\frac{1}{\sqrt{v_{t,d}}+\epsilon}
\right)
$$

所以 RMSprop 等价于对梯度做一个对角矩阵预条件：

$$
\tilde{g}_t = D_t^{-1}g_t
$$

这说明 RMSprop 本质上是在不同参数维度上使用不同的缩放因子。

不过它只使用对角信息，没有考虑参数之间的相关性。

也就是说 RMSprop 近似使用：

$$
\operatorname{diag}(E[g_t^2])
$$

而不是完整的二阶矩阵。

---

## 十七、RMSprop 与二阶优化的关系

在二阶优化中，例如牛顿法，更新方向为：

$$
\theta_{t+1}
=
\theta_t
-
\eta H_t^{-1}g_t
$$

其中：

$$
H_t = \nabla_\theta^2 J(\theta_t)
$$

是 Hessian 矩阵。

RMSprop 的形式：

$$
\theta_{t+1}
=
\theta_t
-
\eta D_t^{-1}g_t
$$

与牛顿法有点相似，因为它也使用了一个缩放矩阵。

但是 RMSprop 中的：

$$
D_t = \operatorname{diag}(\sqrt{v_t}+\epsilon)
$$

不是 Hessian，而是梯度平方的滑动平均。

所以 RMSprop 不是严格的二阶优化方法，而是一种基于梯度历史统计的自适应一阶优化方法。

---

## 十八、RMSprop 的优点

| 优点 | 说明 |
|---|---|
| 自适应学习率 | 每个参数都有自己的有效学习率 |
| 缓解 AdaGrad 学习率过度衰减 | 使用滑动平均而不是无限累加 |
| 适合非平稳目标 | 对近期梯度更敏感 |
| 对梯度尺度不均衡较友好 | 梯度大的方向自动减小步长 |
| 实现简单 | 只需要额外维护一个 $v_t$ |

---

## 十九、RMSprop 的缺点

| 缺点 | 说明 |
|---|---|
| 需要调学习率 | 虽然自适应，但基础学习率 $\eta$ 仍然重要 |
| 需要调 $\rho$ | 不同任务中衰减系数可能影响明显 |
| 没有一阶动量方向累积 | 标准 RMSprop 不像 Momentum 那样加速一致方向 |
| 对初期 $v_t$ 有偏 | 初始化为 0 时，早期 $v_t$ 偏小 |
| 泛化表现不一定优于 SGD | 某些视觉任务中 SGD + Momentum 可能泛化更好 |

---

## 二十、PyTorch 中的 RMSprop

PyTorch 使用方式：

```python
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(10, 1)

optimizer = optim.RMSprop(
    model.parameters(),
    lr=0.01,
    alpha=0.99,
    eps=1e-8,
    weight_decay=0,
    momentum=0,
    centered=False
)

criterion = nn.MSELoss()

x = torch.randn(32, 10)
y = torch.randn(32, 1)

for step in range(100):
    optimizer.zero_grad()

    pred = model(x)
    loss = criterion(pred, y)

    loss.backward()
    optimizer.step()

    if step % 10 == 0:
        print(step, loss.item())
```

---

## 二十一、PyTorch 参数解释

PyTorch 中：

```python
torch.optim.RMSprop(
    params,
    lr=0.01,
    alpha=0.99,
    eps=1e-8,
    weight_decay=0,
    momentum=0,
    centered=False
)
```

对应关系如下：

| PyTorch 参数 | 数学符号 | 含义 |
|---|---|---|
| `lr` | $\eta$ | 基础学习率 |
| `alpha` | $\rho$ | 梯度平方滑动平均衰减系数 |
| `eps` | $\epsilon$ | 数值稳定项 |
| `weight_decay` | - | 权重衰减 |
| `momentum` | - | 是否额外使用动量 |
| `centered` | - | 是否使用中心化 RMSprop |

---

## 二十二、带 Momentum 的 RMSprop

PyTorch 的 RMSprop 可以设置：

```python
momentum=0.9
```

此时它不只是做：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{g_t}{\sqrt{v_t}+\epsilon}
$$

而是先计算缩放后的梯度：

$$
\tilde{g}_t
=
\frac{g_t}{\sqrt{v_t}+\epsilon}
$$

再对它做动量累积：

$$
b_t = \mu b_{t-1} + \tilde{g}_t
$$

然后更新：

$$
\theta_{t+1}
=
\theta_t
-
\eta b_t
$$

| 符号 | 含义 |
|---|---|
| $\mu$ | momentum 系数 |
| $b_t$ | 动量缓冲区 |

这相当于把 RMSprop 的自适应缩放和 Momentum 的方向累积结合起来。

---

## 二十三、Centered RMSprop

PyTorch 中还有一个参数：

```python
centered=True
```

普通 RMSprop 使用：

$$
v_t = E[g_t^2]
$$

然后分母为：

$$
\sqrt{v_t} + \epsilon
$$

Centered RMSprop 会额外估计梯度均值：

$$
m_t = \rho m_{t-1} + (1-\rho)g_t
$$

然后使用梯度方差估计：

$$
v_t - m_t^2
$$

更新变成：

$$
\theta_{t+1}
=
\theta_t
-
\eta
\frac{g_t}
{\sqrt{v_t - m_t^2}+\epsilon}
$$

因为：

$$
\operatorname{Var}(g)
=
E[g^2] - (E[g])^2
$$

所以 centered RMSprop 使用的是梯度方差，而不只是梯度平方均值。

---

## 二十四、RMSprop 的伪代码

```text
输入:
    初始参数 θ0
    学习率 η
    衰减系数 ρ
    稳定项 ε

初始化:
    v0 = 0

for t = 1, 2, 3, ...:
    gt = ∇θ J(θt)

    vt = ρ vt-1 + (1 - ρ) gt^2

    θt+1 = θt - η gt / (sqrt(vt) + ε)
```

如果是逐参数形式：

```text
for each parameter dimension i:
    vt,i = ρ vt-1,i + (1 - ρ) gt,i^2

    θt+1,i = θt,i - η gt,i / (sqrt(vt,i) + ε)
```

---

## 二十五、RMSprop 的 NumPy 简单实现

```python
import numpy as np

def rmsprop_update(theta, grad, v, lr=0.001, rho=0.9, eps=1e-8):
    """
    theta: 参数
    grad: 当前梯度
    v: 梯度平方滑动平均
    lr: 学习率
    rho: 衰减系数
    eps: 稳定项
    """
    v = rho * v + (1 - rho) * (grad ** 2)
    theta = theta - lr * grad / (np.sqrt(v) + eps)
    return theta, v
```

示例：

```python
theta = np.array([1.0, 2.0])
v = np.zeros_like(theta)

for step in range(5):
    grad = np.array([2.0, 0.1])
    theta, v = rmsprop_update(theta, grad, v, lr=0.1, rho=0.9)

    print("step:", step)
    print("theta:", theta)
    print("v:", v)
```

---

## 二十六、RMSprop 常见超参数选择

| 参数 | 常见值 | 说明 |
|---|---|---|
| $\eta$ / `lr` | $10^{-3}$, $10^{-4}$, $10^{-2}$ | 基础学习率 |
| $\rho$ / `alpha` | $0.9$, $0.99$ | 梯度平方滑动平均衰减 |
| $\epsilon$ / `eps` | $10^{-8}$ | 数值稳定 |
| `momentum` | $0$, $0.9$ | 是否使用动量 |
| `centered` | `False` | 是否使用中心化版本 |

常见起点：

```python
optimizer = torch.optim.RMSprop(
    model.parameters(),
    lr=1e-3,
    alpha=0.99,
    eps=1e-8
)
```

对于某些 RNN 或强化学习任务，也常见：

```python
optimizer = torch.optim.RMSprop(
    model.parameters(),
    lr=7e-4,
    alpha=0.99,
    eps=1e-5
)
```

---

## 二十七、RMSprop 常见问题

### 1. RMSprop 的学习率是不是不用调？

不是。

RMSprop 虽然会为每个参数自适应缩放学习率，但基础学习率：

$$
\eta
$$

仍然非常重要。

最终有效学习率是：

$$
\eta_{t,i}
=
\frac{\eta}{\sqrt{v_{t,i}}+\epsilon}
$$

所以如果 $\eta$ 太大，仍然可能震荡甚至发散。

### 2. RMSprop 为什么比 AdaGrad 更适合深度学习？

因为 AdaGrad 的累积量：

$$
G_t = \sum_{k=1}^{t}g_k^2
$$

会不断变大，导致学习率持续变小。

RMSprop 使用：

$$
v_t = \rho v_{t-1} + (1-\rho)g_t^2
$$

历史梯度的影响会指数衰减，不会无限累积。

所以 RMSprop 更适合长时间训练的深度网络。

### 3. RMSprop 是不是 Adam 的简化版？

可以这样理解，但更准确地说：

$$
\text{Adam} = \text{Momentum 的一阶动量} + \text{RMSprop 的二阶动量} + \text{偏差修正}
$$

RMSprop 主要提供了 Adam 中二阶矩估计的思想。

### 4. RMSprop 为什么用平方根？

因为 $v_t$ 是梯度平方的平均：

$$
v_t \approx E[g_t^2]
$$

它的量纲是梯度的平方。

开平方后：

$$
\sqrt{v_t}
$$

恢复到和梯度相同的尺度。

### 5. RMSprop 会不会导致学习率越来越小？

不会像 AdaGrad 那样必然越来越小。

AdaGrad 的分母是历史平方梯度累加：

$$
G_t = G_{t-1}+g_t^2
$$

它单调不减。

RMSprop 的分母来自滑动平均：

$$
v_t = \rho v_{t-1} + (1-\rho)g_t^2
$$

如果后续梯度变小，$v_t$ 也可以逐渐变小。

---

## 二十八、RMSprop 的核心总结

RMSprop 的核心公式是：

$$
v_t = \rho v_{t-1} + (1-\rho)g_t^2
$$

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{v_t}+\epsilon}g_t
$$

它的核心思想是：

> 梯度平方大的参数，说明该方向历史更新幅度较大，应该降低学习率；梯度平方小的参数，说明该方向历史更新幅度较小，可以保持较大的相对学习率。

一句话总结：

**RMSprop = 用梯度平方的指数滑动平均来归一化当前梯度，从而为每个参数自动调整学习率。**

---

## 二十九、和常见优化器的整体对比

| 优化器 | 更新思想 | 公式核心 | 特点 |
|---|---|---|---|
| SGD | 当前梯度下降 | $\theta_{t+1}=\theta_t-\eta g_t$ | 简单，但学习率统一 |
| Momentum | 累积梯度方向 | $m_t=\beta m_{t-1}+(1-\beta)g_t$ | 加速一致方向，减少震荡 |
| AdaGrad | 累积历史梯度平方 | $G_t=G_{t-1}+g_t^2$ | 稀疏特征友好，后期学习率过小 |
| RMSprop | 梯度平方滑动平均 | $v_t=\rho v_{t-1}+(1-\rho)g_t^2$ | 自适应学习率，适合深度网络 |
| Adam | 一阶动量 + 二阶动量 | $m_t, v_t$ | 综合 Momentum 和 RMSprop |

---

## 三十、面试回答版

如果面试中问：

> RMSprop 是什么？为什么提出？公式是什么？

可以这样回答：

RMSprop 是一种自适应学习率优化算法，它主要是为了解决 AdaGrad 中学习率持续衰减过快的问题。AdaGrad 会累积所有历史梯度平方，使得分母越来越大，训练后期学习率可能过小。RMSprop 改为使用梯度平方的指数滑动平均：

$$
v_t = \rho v_{t-1} + (1-\rho)g_t^2
$$

然后用它来归一化当前梯度：

$$
\theta_{t+1}
=
\theta_t
-
\frac{\eta}{\sqrt{v_t}+\epsilon}g_t
$$

其中，$v_t$ 表示每个参数历史梯度平方的滑动平均，$\rho$ 控制历史记忆长度，$\epsilon$ 用于数值稳定。对于梯度经常较大的参数，$v_t$ 较大，有效学习率变小；对于梯度较小的参数，$v_t$ 较小，有效学习率相对较大。因此 RMSprop 可以在不同参数维度上自适应调整学习率，减少震荡并提高训练稳定性。

