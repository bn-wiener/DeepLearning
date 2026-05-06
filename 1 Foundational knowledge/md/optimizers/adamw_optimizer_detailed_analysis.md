# AdamW 优化器详细解析

AdamW 的核心一句话是：

**AdamW = Adam 的自适应梯度更新 + 与梯度更新解耦的权重衰减。**

它不是简单地“Adam 加 L2 正则”，而是专门修正了 Adam 中 **L2 正则与自适应学习率耦合** 所带来的问题。

---

## 一、AdamW 要解决什么问题？

在深度学习中，我们通常要最小化损失函数：

$$
\min_{\theta} \mathcal{L}(\theta)
$$

其中：

$$
\theta
$$

表示模型参数，例如神经网络中的权重矩阵、偏置向量等。

普通梯度下降的更新是：

$$
\theta_t = \theta_{t-1} - \eta \nabla_{\theta}\mathcal{L}(\theta_{t-1})
$$

其中：

$$
\eta
$$

是学习率，

$$
g_t = \nabla_{\theta}\mathcal{L}(\theta_{t-1})
$$

是第 $t$ 步的梯度。

AdamW 的目标是同时解决两个问题：

1. **Adam 如何自适应地调整每个参数的学习率**
2. **如何正确地做 weight decay，避免参数过大**

---

## 二、先回顾 Adam 的核心思想

Adam 全称是：

$$
\text{Adaptive Moment Estimation}
$$

也就是 **自适应矩估计**。

它维护两个动量变量：

$$
m_t
$$

表示梯度的一阶矩估计，也就是梯度均值；

$$
v_t
$$

表示梯度的二阶矩估计，也就是梯度平方的均值。

---

### 1. 梯度定义

第 $t$ 步梯度为：

$$
g_t = \nabla_{\theta}\mathcal{L}(\theta_{t-1})
$$

---

### 2. 一阶矩估计

Adam 对梯度做指数滑动平均：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t
$$

其中：

$$
\beta_1 \in [0,1)
$$

通常取：

$$
\beta_1 = 0.9
$$

它的含义是：当前方向不只看当前梯度，还参考历史梯度方向。

展开来看：

$$
m_t = (1-\beta_1)g_t + \beta_1(1-\beta_1)g_{t-1}
+ \beta_1^2(1-\beta_1)g_{t-2} + \cdots
$$

所以越近的梯度权重越大，越早的梯度权重越小。

---

### 3. 二阶矩估计

Adam 同时对梯度平方做指数滑动平均：

$$
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2
$$

其中：

$$
\beta_2 \in [0,1)
$$

通常取：

$$
\beta_2 = 0.999
$$

这里的平方是逐元素平方：

$$
g_t^2 = g_t \odot g_t
$$

其中：

$$
\odot
$$

表示逐元素乘法。

$v_t$ 可以理解为每个参数维度上的梯度波动强度。

如果某个参数的梯度长期很大，那么对应的 $v_t$ 会变大；如果某个参数的梯度长期很小，那么对应的 $v_t$ 会较小。

---

### 4. 偏差修正

因为 Adam 初始化时：

$$
m_0 = 0
$$

$$
v_0 = 0
$$

所以在训练早期，$m_t$ 和 $v_t$ 会偏向 0。

因此 Adam 使用偏差修正：

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t = \frac{v_t}{1-\beta_2^t}
$$

修正后的更新方向是：

$$
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

其中：

$$
\epsilon
$$

是一个很小的数，通常为：

$$
10^{-8}
$$

用于防止除零，并提升数值稳定性。

---

## 三、Adam 的完整更新公式

标准 Adam 的更新可以写成：

$$
g_t = \nabla_{\theta}\mathcal{L}(\theta_{t-1})
$$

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
\theta_t = \theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

这是 Adam 的基础形式。

---

## 四、L2 正则和 Weight Decay 的区别

这是理解 AdamW 的关键。

很多人容易把下面两个东西混为一谈：

1. **L2 正则化**
2. **Weight Decay**

在普通 SGD 中，它们形式上等价；但在 Adam 这种自适应优化器中，它们不等价。

---

### 1. L2 正则化

原始损失函数是：

$$
\mathcal{L}(\theta)
$$

加入 L2 正则后，目标函数变成：

$$
\mathcal{J}(\theta)
=
\mathcal{L}(\theta)
+
\frac{\lambda}{2}\|\theta\|_2^2
$$

其中：

$$
\lambda
$$

是正则化系数。

对 $\theta$ 求梯度：

$$
\nabla_{\theta}\mathcal{J}(\theta)
=
\nabla_{\theta}\mathcal{L}(\theta)
+
\lambda \theta
$$

也就是说，加入 L2 正则后，梯度变成：

$$
g_t^{\text{L2}}
=
g_t + \lambda \theta_{t-1}
$$

如果把这个梯度送进优化器，那么优化器看到的是：

$$
g_t + \lambda \theta_{t-1}
$$

---

### 2. Weight Decay

Weight Decay 的思想是：每一步更新时，直接让参数按比例缩小。

例如：

$$
\theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta g_t
$$

它可以拆成两部分：

$$
\theta_t
=
\theta_{t-1}
-
\eta g_t
-
\eta \lambda \theta_{t-1}
$$

其中：

$$
-\eta \lambda \theta_{t-1}
$$

就是让权重向 0 衰减的项。

---

## 五、为什么 SGD 中 L2 和 Weight Decay 等价？

对 SGD 来说，如果加入 L2 正则，梯度是：

$$
g_t^{\text{L2}} = g_t + \lambda \theta_{t-1}
$$

SGD 更新为：

$$
\theta_t
=
\theta_{t-1}
-
\eta
(g_t + \lambda \theta_{t-1})
$$

展开：

$$
\theta_t
=
\theta_{t-1}
-
\eta g_t
-
\eta \lambda \theta_{t-1}
$$

整理：

$$
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta g_t
$$

这刚好就是 Weight Decay 的形式。

所以在普通 SGD 中：

$$
\text{L2 Regularization}
\equiv
\text{Weight Decay}
$$

---

## 六、为什么 Adam 中 L2 和 Weight Decay 不等价？

Adam 的更新不是简单的：

$$
\theta_t = \theta_{t-1} - \eta g_t
$$

而是：

$$
\theta_t
=
\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

如果把 L2 正则项加进梯度：

$$
g_t^{\text{L2}} = g_t + \lambda \theta_{t-1}
$$

那么 Adam 的一阶矩和二阶矩会变成：

$$
m_t
=
\beta_1m_{t-1}
+
(1-\beta_1)(g_t+\lambda\theta_{t-1})
$$

$$
v_t
=
\beta_2v_{t-1}
+
(1-\beta_2)(g_t+\lambda\theta_{t-1})^2
$$

问题就在这里。

L2 正则项：

$$
\lambda \theta_{t-1}
$$

不仅参与了最终更新，还进入了 $m_t$ 和 $v_t$。

也就是说，正则化项会被 Adam 的自适应机制重新缩放。

最终的参数衰减不再是简单的：

$$
-\eta\lambda\theta_{t-1}
$$

而是经过了：

$$
\frac{1}{\sqrt{\hat{v}_t}+\epsilon}
$$

这种逐参数缩放。

---

## 七、Adam 中耦合式 L2 正则的问题

如果使用 Adam，并且把 weight_decay 当作 L2 正则加入梯度，那么更新大致是：

$$
g_t^{\text{reg}}
=
g_t + \lambda\theta_{t-1}
$$

然后：

$$
m_t
=
\beta_1m_{t-1}
+
(1-\beta_1)g_t^{\text{reg}}
$$

$$
v_t
=
\beta_2v_{t-1}
+
(1-\beta_2)(g_t^{\text{reg}})^2
$$

最后：

$$
\theta_t
=
\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

这意味着正则项：

$$
\lambda\theta
$$

也被 Adam 当成普通梯度一样处理。

问题是：

**weight decay 本来应该是直接把参数向 0 拉近，而不是被每个参数的二阶矩重新缩放。**

对于 Adam 来说，每个参数的有效学习率不同：

$$
\eta_{t,i}^{\text{eff}}
=
\frac{\eta}{\sqrt{\hat{v}_{t,i}}+\epsilon}
$$

所以第 $i$ 个参数上的 L2 衰减效果近似变成：

$$
-\eta
\frac{\lambda\theta_{t-1,i}}{\sqrt{\hat{v}_{t,i}}+\epsilon}
$$

这说明不同参数维度的衰减强度会被 $v_t$ 改变。

如果某个参数维度的 $\hat{v}_{t,i}$ 很大，那么：

$$
\frac{1}{\sqrt{\hat{v}_{t,i}}+\epsilon}
$$

会很小，导致该参数的衰减弱。

如果某个参数维度的 $\hat{v}_{t,i}$ 很小，那么衰减会被放大。

这不符合 weight decay 原本想要的统一收缩效果。

---

## 八、AdamW 的核心思想：解耦 Weight Decay

AdamW 的 W 就是：

$$
\text{Weight Decay}
$$

AdamW 的关键是：

**不要把 weight decay 加进梯度里，而是在 Adam 更新之外，单独对参数做衰减。**

也就是把 Adam 的梯度更新和权重衰减拆开。

---

## 九、AdamW 的完整数学公式

设第 $t$ 步的真实损失梯度为：

$$
g_t = \nabla_{\theta}\mathcal{L}(\theta_{t-1})
$$

注意这里的 $g_t$ 不包含：

$$
\lambda\theta_{t-1}
$$

也就是说，AdamW 不把 weight decay 写进梯度。

---

### 1. 一阶矩更新

$$
m_t
=
\beta_1m_{t-1}
+
(1-\beta_1)g_t
$$

---

### 2. 二阶矩更新

$$
v_t
=
\beta_2v_{t-1}
+
(1-\beta_2)g_t^2
$$

---

### 3. 偏差修正

$$
\hat{m}_t
=
\frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t
=
\frac{v_t}{1-\beta_2^t}
$$

---

### 4. Adam 梯度更新项

$$
u_t
=
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

其中：

$$
u_t
$$

是 Adam 计算出来的自适应更新方向。

---

### 5. 解耦式 Weight Decay

AdamW 的更新为：

$$
\theta_t
=
\theta_{t-1}
-
\eta u_t
-
\eta\lambda\theta_{t-1}
$$

也可以写成：

$$
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

这就是 AdamW 的核心公式。

---

## 十、Adam 和 AdamW 的核心区别

### Adam 使用 L2 正则时

$$
g_t^{\text{reg}}
=
g_t + \lambda\theta_{t-1}
$$

$$
m_t
=
\beta_1m_{t-1}
+
(1-\beta_1)g_t^{\text{reg}}
$$

$$
v_t
=
\beta_2v_{t-1}
+
(1-\beta_2)(g_t^{\text{reg}})^2
$$

$$
\theta_t
=
\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

此时正则项被混入 Adam 的动量和自适应缩放中。

---

### AdamW

$$
g_t
=
\nabla_{\theta}\mathcal{L}(\theta_{t-1})
$$

$$
m_t
=
\beta_1m_{t-1}
+
(1-\beta_1)g_t
$$

$$
v_t
=
\beta_2v_{t-1}
+
(1-\beta_2)g_t^2
$$

$$
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

此时 weight decay 不参与 $m_t$、$v_t$ 的计算，而是直接作用在参数上。

---

## 十一、从逐元素角度理解 AdamW

假设参数向量为：

$$
\theta =
(\theta_1,\theta_2,\ldots,\theta_d)
$$

梯度为：

$$
g_t =
(g_{t,1},g_{t,2},\ldots,g_{t,d})
$$

AdamW 对第 $i$ 个参数的更新为：

$$
m_{t,i}
=
\beta_1m_{t-1,i}
+
(1-\beta_1)g_{t,i}
$$

$$
v_{t,i}
=
\beta_2v_{t-1,i}
+
(1-\beta_2)g_{t,i}^2
$$

$$
\hat{m}_{t,i}
=
\frac{m_{t,i}}{1-\beta_1^t}
$$

$$
\hat{v}_{t,i}
=
\frac{v_{t,i}}{1-\beta_2^t}
$$

$$
\theta_{t,i}
=
(1-\eta\lambda)\theta_{t-1,i}
-
\eta
\frac{\hat{m}_{t,i}}{\sqrt{\hat{v}_{t,i}}+\epsilon}
$$

可以看到：

$$
(1-\eta\lambda)
$$

对所有参数维度是统一的。

而 Adam 的自适应部分：

$$
\frac{1}{\sqrt{\hat{v}_{t,i}}+\epsilon}
$$

只作用在真实梯度更新项上。

这就是 **decoupled weight decay** 的含义。

---

## 十二、矩阵形式表示

对于神经网络某一层参数矩阵：

$$
W \in \mathbb{R}^{m \times n}
$$

第 $t$ 步梯度为：

$$
G_t = \nabla_W \mathcal{L}(W_{t-1})
$$

AdamW 的矩阵形式为：

$$
M_t
=
\beta_1M_{t-1}
+
(1-\beta_1)G_t
$$

$$
V_t
=
\beta_2V_{t-1}
+
(1-\beta_2)(G_t \odot G_t)
$$

$$
\hat{M}_t
=
\frac{M_t}{1-\beta_1^t}
$$

$$
\hat{V}_t
=
\frac{V_t}{1-\beta_2^t}
$$

$$
W_t
=
(1-\eta\lambda)W_{t-1}
-
\eta
\frac{\hat{M}_t}{\sqrt{\hat{V}_t}+\epsilon}
$$

其中所有除法、平方根、乘法都是逐元素操作。

---

## 十三、AdamW 的算法流程

给定：

$$
\theta_0
$$

$$
m_0 = 0
$$

$$
v_0 = 0
$$

超参数：

$$
\eta > 0
$$

$$
\beta_1, \beta_2 \in [0,1)
$$

$$
\epsilon > 0
$$

$$
\lambda \ge 0
$$

对于：

$$
t = 1,2,\ldots,T
$$

执行：

$$
g_t = \nabla_{\theta}\mathcal{L}(\theta_{t-1})
$$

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
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

---

## 十四、AdamW 中每个超参数的含义

| 超参数 | 常见值 | 含义 |
|---|---:|---|
| $\eta$ | $10^{-3}$、$3\times10^{-4}$、$10^{-4}$ | 学习率 |
| $\beta_1$ | 0.9 | 一阶动量衰减系数 |
| $\beta_2$ | 0.999 | 二阶动量衰减系数 |
| $\epsilon$ | $10^{-8}$ | 数值稳定项 |
| $\lambda$ | 0.01、0.05、0.1 | weight decay 系数 |

---

## 十五、AdamW 的直观理解

AdamW 可以分成两步理解。

第一步，Adam 根据梯度方向更新参数：

$$
\theta_{t-\frac{1}{2}}
=
\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

第二步，对参数做权重衰减：

$$
\theta_t
=
\theta_{t-\frac{1}{2}}
-
\eta\lambda\theta_{t-1}
$$

合起来：

$$
\theta_t
=
\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
-
\eta\lambda\theta_{t-1}
$$

也就是：

$$
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

直观上：

- Adam 负责：**怎么沿着损失下降方向走**
- Weight decay 负责：**不要让权重变得过大**
- AdamW 负责：**把这两件事分开做**

---

## 十六、为什么 AdamW 泛化能力通常比 Adam 更好？

Adam 的优势是训练快、收敛稳定，但传统 Adam 加 L2 正则时，正则项会被自适应学习率改变。

这会导致：

$$
\lambda
$$

不再是一个干净的权重衰减强度。

AdamW 把 weight decay 解耦后：

$$
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta u_t
$$

权重衰减变得更加直接、可控。

因此在很多现代深度学习任务中，尤其是 Transformer、BERT、GPT、ViT 等模型中，AdamW 通常比 Adam 更常用。

---

## 十七、AdamW 和 SGD with Momentum 的关系

SGD with Momentum 更新为：

$$
v_t = \mu v_{t-1} + g_t
$$

$$
\theta_t = \theta_{t-1} - \eta v_t
$$

带 weight decay 时：

$$
\theta_t = (1-\eta\lambda)\theta_{t-1} - \eta v_t
$$

AdamW 和它的区别在于：

AdamW 额外引入了二阶矩：

$$
v_t = \beta_2v_{t-1} + (1-\beta_2)g_t^2
$$

并用：

$$
\sqrt{\hat{v}_t}
$$

对梯度更新进行逐元素缩放。

所以 AdamW 可以看作：

$$
\text{Momentum}
+
\text{Adaptive Learning Rate}
+
\text{Decoupled Weight Decay}
$$

---

## 十八、AdamW 的 PyTorch 使用

PyTorch 中直接使用：

```python
import torch

model = torch.nn.Linear(10, 2)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01
)
```

训练过程：

```python
criterion = torch.nn.CrossEntropyLoss()

for x, y in dataloader:
    logits = model(x)
    loss = criterion(logits, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

这里：

```python
weight_decay=0.01
```

表示 AdamW 中的解耦式 weight decay。

---

## 十九、哪些参数通常不做 weight decay？

在实际训练中，不是所有参数都适合做 weight decay。

通常对下面这些参数不做 weight decay：

1. bias 参数
2. LayerNorm 的 weight
3. BatchNorm 的 weight
4. BatchNorm 的 bias
5. Embedding 中某些特殊参数，视任务而定

原因是这些参数往往不是普通意义上的权重矩阵，对它们做 weight decay 可能影响训练稳定性。

常见写法：

```python
decay_params = []
no_decay_params = []

for name, param in model.named_parameters():
    if not param.requires_grad:
        continue

    if (
        name.endswith("bias")
        or "norm" in name.lower()
        or "bn" in name.lower()
        or "layernorm" in name.lower()
    ):
        no_decay_params.append(param)
    else:
        decay_params.append(param)

optimizer = torch.optim.AdamW(
    [
        {"params": decay_params, "weight_decay": 0.01},
        {"params": no_decay_params, "weight_decay": 0.0},
    ],
    lr=1e-3,
    betas=(0.9, 0.999),
    eps=1e-8
)
```

---

## 二十、AdamW 的手写简化实现

下面给出一个简化版 AdamW，帮助理解底层更新过程。

```python
import torch

class SimpleAdamW:
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01
    ):
        self.params = list(params)
        self.lr = lr
        self.beta1 = betas[0]
        self.beta2 = betas[1]
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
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

            p.mul_(1 - self.lr * self.weight_decay)

            p.addcdiv_(
                m_hat,
                torch.sqrt(v_hat) + self.eps,
                value=-self.lr
            )

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
```

其中这句：

```python
p.mul_(1 - self.lr * self.weight_decay)
```

对应：

$$
\theta \leftarrow (1-\eta\lambda)\theta
$$

这句：

```python
p.addcdiv_(
    m_hat,
    torch.sqrt(v_hat) + self.eps,
    value=-self.lr
)
```

对应：

$$
\theta
\leftarrow
\theta
-
\eta
\frac{\hat{m}}{\sqrt{\hat{v}}+\epsilon}
$$

---

## 二十一、AdamW 与 Adam 的代码级区别

如果是错误的 Adam + L2 正则思路，可能是：

```python
g = p.grad + weight_decay * p
```

然后再把 `g` 放进 Adam 的动量和二阶矩中。

也就是：

```python
m = beta1 * m + (1 - beta1) * g
v = beta2 * v + (1 - beta2) * (g * g)
```

这就是耦合式做法。

而 AdamW 是：

```python
g = p.grad

m = beta1 * m + (1 - beta1) * g
v = beta2 * v + (1 - beta2) * (g * g)

p = p * (1 - lr * weight_decay)
p = p - lr * m_hat / (sqrt(v_hat) + eps)
```

核心区别就是：

$$
\lambda\theta
$$

是否被加入到 $g_t$ 里。

AdamW 中不加入。

---

## 二十二、AdamW 的优点

| 优点 | 说明 |
|---|---|
| 收敛快 | 继承 Adam 的自适应学习率能力 |
| 稳定性好 | 一阶、二阶矩估计让更新更平滑 |
| 正则更合理 | weight decay 不被自适应缩放干扰 |
| 泛化更好 | 通常比 Adam + L2 正则更适合现代深度模型 |
| 调参更清晰 | learning rate 和 weight decay 的作用更独立 |

---

## 二十三、AdamW 的缺点

| 缺点 | 说明 |
|---|---|
| 显存开销较大 | 每个参数需要保存 $m_t$ 和 $v_t$ |
| 超参数较多 | 需要设置 lr、betas、eps、weight_decay |
| 对学习率仍敏感 | 学习率过大仍然可能发散 |
| 并不总是泛化最强 | 有些视觉任务中 SGD + Momentum 仍可能表现更好 |
| weight decay 需要排除部分参数 | bias、norm 参数通常不应衰减 |

---

## 二十四、AdamW 的常见超参数选择

### 1. 普通深度学习任务

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-2
)
```

适合 MLP、小型 CNN、普通实验。

---

### 2. Transformer / NLP / 大模型微调

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01
)
```

常见于 BERT 类模型微调。

---

### 3. Vision Transformer / 大模型预训练

常见设置：

$$
\eta \in [10^{-4}, 10^{-3}]
$$

$$
\lambda \in [0.01, 0.1]
$$

有时 ViT、MAE、ConvNeXt 等模型会使用更大的 weight decay，例如：

$$
0.05
$$

或：

$$
0.1
$$

具体取决于 batch size、数据量、增强策略和训练轮数。

---

## 二十五、AdamW 与学习率调度器

AdamW 通常和学习率调度器一起使用。

例如：

1. Warmup
2. Cosine decay
3. Linear decay
4. Step decay

Transformer 中常见：

$$
\text{warmup} + \text{cosine decay}
$$

训练前期学习率从 0 慢慢升高：

$$
\eta_t =
\eta_{\max}\frac{t}{T_{\text{warmup}}}
$$

训练后期使用余弦衰减：

$$
\eta_t
=
\eta_{\min}
+
\frac{1}{2}
(\eta_{\max}-\eta_{\min})
\left(
1+
\cos
\frac{\pi(t-T_{\text{warmup}})}
{T-T_{\text{warmup}}}
\right)
$$

AdamW 中 weight decay 实际衰减量是：

$$
\eta_t \lambda
$$

所以学习率调度也会影响每一步的衰减强度。

---

## 二十六、AdamW 中 weight decay 的实际含义

AdamW 的更新：

$$
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta u_t
$$

其中：

$$
1-\eta\lambda
$$

是每一步参数保留的比例。

例如：

$$
\eta = 10^{-3}
$$

$$
\lambda = 0.01
$$

那么：

$$
1-\eta\lambda
=
1 - 10^{-3}\times 0.01
=
0.99999
$$

也就是说，每一步参数会先乘上：

$$
0.99999
$$

单步看起来很小，但训练很多步后会积累出明显效果。

如果训练 $T$ 步，并暂时忽略梯度项，那么参数衰减大致为：

$$
\theta_T
\approx
(1-\eta\lambda)^T\theta_0
$$

当 $\eta\lambda$ 很小时：

$$
(1-\eta\lambda)^T
\approx
e^{-\eta\lambda T}
$$

所以 weight decay 可以理解为一种指数式参数收缩。

---

## 二十七、为什么 bias 和 norm 不常做 weight decay？

对于普通权重矩阵：

$$
W
$$

weight decay 有助于控制模型复杂度。

但对于 bias：

$$
b
$$

它只是平移项，不像权重矩阵那样直接控制特征放大程度。

对于 LayerNorm：

$$
\text{LayerNorm}(x)
=
\gamma
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
+
\beta
$$

其中：

$$
\gamma
$$

和：

$$
\beta
$$

是缩放和平移参数。

如果对 $\gamma$、$\beta$ 做 weight decay，可能会影响归一化层的表达能力和稳定性。

所以工程中通常设置：

$$
\lambda_{\text{bias}} = 0
$$

$$
\lambda_{\text{norm}} = 0
$$

---

## 二十八、AdamW 与过拟合

Weight decay 的作用是抑制参数过大。

如果模型过拟合，通常表现为：

$$
\mathcal{L}_{train} \downarrow
$$

但：

$$
\mathcal{L}_{val} \uparrow
$$

或者验证集指标下降。

此时可以适当增大：

$$
\lambda
$$

例如从：

$$
0.01
$$

增加到：

$$
0.05
$$

甚至：

$$
0.1
$$

但过大的 weight decay 会导致欠拟合，因为参数被压得太小，模型表达能力下降。

---

## 二十九、AdamW 的底层数学本质

AdamW 可以从三个层面理解。

---

### 1. 一阶矩：估计下降方向

$$
m_t
=
\mathbb{E}_{\text{EMA}}[g_t]
$$

它近似表示历史梯度的指数加权平均。

作用是降低梯度噪声，使方向更稳定。

---

### 2. 二阶矩：估计梯度尺度

$$
v_t
=
\mathbb{E}_{\text{EMA}}[g_t^2]
$$

它近似表示每个参数维度上的梯度能量。

作用是自动调节每个参数的更新幅度。

---

### 3. 解耦衰减：直接约束参数范数

$$
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta u_t
$$

其中：

$$
(1-\eta\lambda)\theta_{t-1}
$$

直接控制参数范数，避免权重无约束增大。

因此 AdamW 的整体思想是：

$$
\text{平滑梯度方向}
+
\text{自适应缩放步长}
+
\text{独立控制参数大小}
$$

---

## 三十、AdamW 的面试高频问题

### 1. AdamW 和 Adam 的区别是什么？

AdamW 将 weight decay 从梯度更新中解耦出来。

Adam 加 L2 正则时：

$$
g_t^{\text{reg}} = g_t + \lambda\theta
$$

这个正则项会进入 Adam 的一阶矩和二阶矩。

AdamW 中：

$$
g_t = \nabla_\theta \mathcal{L}(\theta)
$$

weight decay 单独作用：

$$
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

---

### 2. AdamW 为什么比 Adam 更适合 weight decay？

因为 AdamW 中 weight decay 不会被：

$$
\frac{1}{\sqrt{\hat{v}_t}+\epsilon}
$$

重新缩放。

它直接对参数做统一比例收缩：

$$
\theta \leftarrow (1-\eta\lambda)\theta
$$

因此正则化效果更加可控。

---

### 3. AdamW 是不是 Adam 加 L2 正则？

不是。

Adam + L2 是把：

$$
\lambda\theta
$$

加进梯度。

AdamW 是把 weight decay 独立出来：

$$
\theta \leftarrow \theta - \eta\lambda\theta
$$

所以 AdamW 是解耦式 weight decay，而不是简单的 L2 正则。

---

### 4. AdamW 中 weight_decay 越大越好吗？

不是。

weight_decay 太小，正则化不足，可能过拟合。

weight_decay 太大，参数被过度压缩，可能欠拟合。

常见从：

$$
0.01
$$

开始调。

---

### 5. AdamW 需要调学习率吗？

需要。

AdamW 虽然自适应，但学习率依然重要。

学习率过大可能发散，过小可能收敛慢。

常见范围：

$$
10^{-5} \sim 10^{-3}
$$

模型越大、微调任务越敏感，学习率通常越小。

---

## 三十一、一页速记版

| 项目 | AdamW |
|---|---|
| 全称 | Adam with Decoupled Weight Decay |
| 核心思想 | Adam 更新和 weight decay 解耦 |
| 一阶矩 | $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ |
| 二阶矩 | $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$ |
| 偏差修正 | $\hat{m}_t=\frac{m_t}{1-\beta_1^t}$，$\hat{v}_t=\frac{v_t}{1-\beta_2^t}$ |
| 参数更新 | $\theta_t=(1-\eta\lambda)\theta_{t-1}-\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$ |
| Adam 的问题 | L2 正则项会进入 $m_t$、$v_t$，被自适应缩放 |
| AdamW 的优势 | weight decay 更干净、更可控，泛化通常更好 |
| 常见 lr | $10^{-5}\sim10^{-3}$ |
| 常见 weight_decay | 0.01、0.05、0.1 |
| 常见场景 | Transformer、BERT、GPT、ViT、ConvNeXt、现代深度网络 |
| 不常衰减的参数 | bias、LayerNorm、BatchNorm 参数 |

---

## 三十二、最终总结

AdamW 的完整更新公式是：

$$
g_t = \nabla_{\theta}\mathcal{L}(\theta_{t-1})
$$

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
\theta_t
=
(1-\eta\lambda)\theta_{t-1}
-
\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

其中：

$$
(1-\eta\lambda)\theta_{t-1}
$$

是解耦式 weight decay；

$$
-\eta
\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

是 Adam 的自适应梯度更新。

所以 AdamW 的本质是：

$$
\boxed{
\text{AdamW}
=
\text{Adam 自适应优化}
+
\text{Decoupled Weight Decay}
}
$$

它之所以重要，是因为它让：

$$
\text{优化方向}
$$

和：

$$
\text{参数范数约束}
$$

分开控制，从而比传统 Adam + L2 正则更加合理，也更适合现代深度学习模型。

