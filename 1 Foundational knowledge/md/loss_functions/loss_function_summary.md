**深度学习 Loss 函数全面总结**

*概念、公式、PyTorch 实现、常见错误与面试主线*

本文结合前面对 Loss、CrossEntropyLoss、NLLLoss、BCEWithLogitsLoss 以及激活函数配合关系的讨论整理，重点面向深度学习工程实现与面试复习。

核心结论：

- Loss 函数用于衡量模型预测和真实标签之间的差距，是训练时的优化目标。

- CrossEntropyLoss 输入 logits，内部等价于 LogSoftmax + NLLLoss，不要手动先 Softmax。

- BCEWithLogitsLoss 输入 logits，内部包含稳定版 Sigmoid + BCE，不要手动先 Sigmoid。

- NLLLoss 输入 log_probs，需要先做 LogSoftmax。

- 回归任务通常输出连续值，不加输出层激活。

# 目录

- 一、Loss 函数的定位

- 二、Loss、梯度和优化器的关系

- 三、Loss 与激活函数的关系

- 四、logits、概率和 log 概率

- 五、回归任务 Loss

- 六、二分类 Loss

- 七、多分类 Loss：CrossEntropyLoss

- 八、NLLLoss

- 九、多标签分类 Loss

- 十、类别不平衡处理

- 十一、reduction 与 ignore_index

- 十二、语义分割与语言模型中的 Loss

- 十三、KLDivLoss 与知识蒸馏

- 十四、自定义 Loss

- 十五、完整训练示例

- 十六、常见错误总结

- 十七、Loss 选择速查表

- 十八、面试高频问题

- 十九、一页速记版

# 一、Loss 函数的定位

Loss 函数，也叫损失函数、代价函数或目标函数，是深度学习训练中的核心组件。它用于衡量模型预测结果和真实标签之间的差距。神经网络训练的本质目标是通过不断更新模型参数，让 loss 尽可能小。

> 输入 x
> ↓
> 模型 forward
> ↓
> 得到预测值 y_pred 或 logits
> ↓
> 和真实标签 y_true 计算 loss
> ↓
> loss.backward()
> ↓
> optimizer.step()
> ↓
> 更新模型参数

因此，loss 函数相当于模型训练时的“评分规则”。它告诉模型当前预测错了多少，反向传播根据这个错误信号计算梯度，优化器再根据梯度更新参数。

# 二、Loss、梯度和优化器的关系

| **组件**  | **作用**                       |
|-----------|--------------------------------|
| Loss 函数 | 衡量预测值和真实标签之间的差距 |
| 反向传播  | 根据 loss 计算每个参数的梯度   |
| 优化器    | 根据梯度更新参数               |

> loss 是目标信号
> 梯度是调整方向
> 优化器是执行更新的人

如果训练 loss 很低但验证 loss 很高，通常说明模型可能过拟合。因此不能只看训练 loss，还要结合验证集 loss、准确率、召回率、F1、AUC 等指标。

# 三、Loss 与激活函数的关系

Loss 函数和输出层激活函数关系非常紧密。在 PyTorch 中，很多 loss 已经内部包含了数值稳定版本的 Sigmoid、Softmax 或 LogSoftmax，因此训练时通常不需要手动添加输出层激活。

| **任务**        | **模型输出** | **推荐 loss**                | **是否手动加激活**  |
|-----------------|--------------|------------------------------|---------------------|
| 回归            | 连续值       | MSELoss / L1Loss / HuberLoss | 通常不加            |
| 二分类          | 1 个 logit   | BCEWithLogitsLoss            | 不手动 Sigmoid      |
| 多分类          | C 个 logits  | CrossEntropyLoss             | 不手动 Softmax      |
| 多标签分类      | C 个 logits  | BCEWithLogitsLoss            | 不手动 Sigmoid      |
| 已输出 log 概率 | log_probs    | NLLLoss                      | 前面需要 LogSoftmax |

最重要的工程原则：

> CrossEntropyLoss 输入 logits，不要先 Softmax。
> BCEWithLogitsLoss 输入 logits，不要先 Sigmoid。
> NLLLoss 输入 log_probs，需要先 LogSoftmax。
> 回归任务通常不加输出层激活。

# 四、logits、概率和 log 概率

| **概念** | **含义**                                               | **示例**            |
|----------|--------------------------------------------------------|---------------------|
| logits   | 模型最后一层直接输出的原始分数，可以为负，不要求和为 1 | \[2.0, 1.0, 0.1\]   |
| 概率     | 经过 Sigmoid 或 Softmax 后的输出，通常在 0 到 1 之间   | softmax(logits)     |
| log 概率 | 概率取对数后的结果                                     | log_softmax(logits) |

普通分类训练通常让模型输出 logits，然后把 logits 直接交给对应的 loss。

# 五、回归任务 Loss

回归任务的目标是预测连续值，例如房价、温度、销量、坐标、分数等。

## 5.1 MSELoss：均方误差

$$
\mathrm{MSE}=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
$$

MSELoss 对大误差敏感，因为误差会被平方；它优化平滑，适合梯度下降，但容易受异常值影响。

```python
pred = torch.tensor([[2.5], [3.0], [4.2]])
target = torch.tensor([[3.0], [2.5], [4.0]])
loss_fn = nn.MSELoss()
loss = loss_fn(pred, target)
def mse_loss(pred, target, reduction="mean"):
    loss = (pred - target) ** 2
    if reduction == "mean": return loss.mean()
    if reduction == "sum": return loss.sum()
    if reduction == "none": return loss
    raise ValueError("reduction must be 'mean', 'sum', or 'none'")
```

## 5.2 L1Loss / MAE：平均绝对误差

$$
\mathrm{MAE}=\frac{1}{N}\sum_{i=1}^{N}|\hat{y}_i-y_i|
$$

L1Loss 不会像 MSE 那样平方放大大误差，因此对异常值更稳健。

```python
loss_fn = nn.L1Loss()
loss = loss_fn(pred, target)
```

## 5.3 SmoothL1Loss / HuberLoss

SmoothL1Loss 和 HuberLoss 介于 MSE 和 MAE 之间：误差小时像 MSE，优化更平滑；误差大时像 MAE，降低异常值影响。

```python
loss_fn = nn.SmoothL1Loss()
loss = loss_fn(pred, target)
loss_fn = nn.HuberLoss(delta=1.0)
loss = loss_fn(pred, target)
```

| **场景**                   | **推荐 loss**      |
|----------------------------|--------------------|
| 数据干净，希望强惩罚大误差 | MSELoss            |
| 数据有异常值               | L1Loss / HuberLoss |
| 目标检测框回归             | SmoothL1Loss       |

# 六、二分类 Loss

二分类任务中，每个样本只有两个结果，例如是猫/不是猫、有病/没病、欺诈/非欺诈。标签通常是 0 或 1。

## 6.1 BCELoss

$$
\mathrm{BCE}(y,p)=-\left[y\log p+(1-y)\log(1-p)\right]
$$

BCELoss 输入必须是概率，因此需要提前对 logits 做 Sigmoid。但工程中更推荐 BCEWithLogitsLoss。

```python
prob = torch.sigmoid(logits)
loss_fn = nn.BCELoss()
loss = loss_fn(prob, target)
```

## 6.2 BCEWithLogitsLoss：二分类首选

BCEWithLogitsLoss 内部相当于稳定版的 Sigmoid + BCELoss。它不是简单地先 Sigmoid 再 BCE，而是使用更稳定的数学形式直接在 logits 上计算。

```python
logits = torch.tensor([[2.0], [-1.0], [0.5]])
target = torch.tensor([[1.0], [0.0], [1.0]])
loss_fn = nn.BCEWithLogitsLoss()
loss = loss_fn(logits, target)
```

错误写法：

```python
prob = torch.sigmoid(logits)
loss = nn.BCEWithLogitsLoss()(prob, target)
```

错误原因：BCEWithLogitsLoss 需要输入 logits。如果提前 Sigmoid，相当于把概率当成 logits 传入。

## 6.3 二分类模型写法

```python
model = nn.Sequential(
    nn.Linear(input_dim, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)
loss_fn = nn.BCEWithLogitsLoss()
logits = model(x)
loss = loss_fn(logits, y.float().view(-1, 1))
# 推理阶段
prob = torch.sigmoid(logits)
pred = (prob > 0.5).long()
```

## 6.4 BCEWithLogitsLoss 手写稳定实现

```python
def bce_with_logits_stable(logits, target, reduction="mean"):
    loss = torch.clamp(logits, min=0) - logits * target + torch.log1p(torch.exp(-torch.abs(logits)))
    if reduction == "mean": return loss.mean()
    if reduction == "sum": return loss.sum()
    if reduction == "none": return loss
    raise ValueError("reduction must be 'mean', 'sum', or 'none'")
```

# 七、多分类 Loss：CrossEntropyLoss

多分类任务是多个类别中选一个。CrossEntropyLoss 是多分类任务中最常用的 loss。

核心关系：

$$
\mathrm{CrossEntropyLoss}=\mathrm{LogSoftmax}+\mathrm{NLLLoss}
$$

## 7.1 数学公式

$$
L_i=-\log\frac{\exp(z_{i,y_i})}{\sum_{j=1}^{C}\exp(z_{i,j})}=-\log p_{i,y_i}
$$

真实类别概率越高，loss 越小；真实类别概率越低，loss 越大。

## 7.2 输入格式

```python
logits = torch.tensor([
    [2.0, 1.0, 0.1],
    [0.5, 2.5, 0.3],
    [1.2, 0.2, 3.1]
])
target = torch.tensor([0, 1, 2])
loss = nn.CrossEntropyLoss()(logits, target)
```

| **项目**     | **要求**                    |
|--------------|-----------------------------|
| logits shape | \[batch_size, num_classes\] |
| target shape | \[batch_size\]              |
| target dtype | torch.long                  |
| target 内容  | 类别下标，不是 one-hot      |
| 输出层       | 不加 Softmax                |

## 7.3 为什么不先 Softmax

CrossEntropyLoss 内部已经包含 LogSoftmax。训练时直接输入 logits 更稳定。

```python
# 错误
prob = torch.softmax(logits, dim=1)
loss = nn.CrossEntropyLoss()(prob, target)
# 正确
loss = nn.CrossEntropyLoss()(logits, target)
```

## 7.4 重点补充：torch 中 log(softmax(x)) 的稳定实现

数学上，LogSoftmax 等价于先做 Softmax 再取 log：

$$
\log\operatorname{softmax}(x_i)=\log\frac{\exp(x_i)}{\sum_j\exp(x_j)}
$$

展开后可写成：

$$
\log\operatorname{softmax}(x_i)=x_i-\log\sum_j\exp(x_j)
$$

但是如果直接计算 exp(x_j)，当 x_j 很大时容易数值溢出。因此 PyTorch 不建议分开计算 log(softmax(x))，而是使用稳定形式。核心思想是用 logsumexp：

$$
\log\operatorname{softmax}(x)=x-\operatorname{logsumexp}(x)
$$

其中 logsumexp 本身也会使用稳定计算：

$$
\operatorname{logsumexp}(x)=m+\log\sum_j\exp(x_j-m),\quad m=\max_j x_j
$$

因此完整稳定形式可以理解为：

$$
\begin{aligned}
m&=\max(x,\mathrm{dim},\mathrm{keepdim}=\mathrm{True})\\
\operatorname{logsumexp}(x)&=m+\log\sum_j\exp(x_j-m)\\
\log\operatorname{softmax}(x)&=x-\operatorname{logsumexp}(x)
\end{aligned}
$$

这就是 torch.log_softmax 比 torch.log(torch.softmax(x)) 更推荐的原因：它不仅更快，而且能避免 softmax 和 log 分开计算带来的溢出、下溢和梯度不稳定。

```python
def log_softmax_stable(x, dim=1):
    m = x.max(dim=dim, keepdim=True).values
    logsumexp = m + torch.log(torch.exp(x - m).sum(dim=dim, keepdim=True))
    return x - logsumexp
    log_probs = log_softmax_stable(logits, dim=1)
    loss = nn.NLLLoss()(log_probs, target)
```

## 7.5 CrossEntropyLoss 手写实现

```python
def cross_entropy_loss(logits, target, reduction="mean"):
    log_probs = torch.log_softmax(logits, dim=1)
    batch_indices = torch.arange(logits.shape[0], device=logits.device)
    loss = -log_probs[batch_indices, target]
    if reduction == "mean": return loss.mean()
    if reduction == "sum": return loss.sum()
    if reduction == "none": return loss
    raise ValueError("reduction must be 'mean', 'sum', or 'none'")
```

# 八、NLLLoss

NLLLoss 全称是 Negative Log Likelihood Loss，中文叫负对数似然损失。它的作用是从 log_probs 中取出真实类别对应的 log 概率，然后加负号，最后求平均。

$$
L_i=-\log P(y_i\mid x_i)
$$

NLLLoss 的输入不是 logits，也不是普通概率，而是 log 概率。

```python
log_probs = torch.log_softmax(logits, dim=1)
loss = nn.NLLLoss()(log_probs, target)
# 错误：NLLLoss 不会帮你做 LogSoftmax
loss = nn.NLLLoss()(logits, target)
```

NLLLoss 和 CrossEntropyLoss 的关系：

```python
loss1 = nn.CrossEntropyLoss()(logits, target)
loss2 = nn.NLLLoss()(torch.log_softmax(logits, dim=1), target)
# loss1 和 loss2 数值一致
def nll_loss(log_probs, target, reduction="mean"):
    batch_indices = torch.arange(log_probs.shape[0], device=log_probs.device)
    loss = -log_probs[batch_indices, target]
    if reduction == "mean": return loss.mean()
    if reduction == "sum": return loss.sum()
    if reduction == "none": return loss
    raise ValueError("reduction must be 'mean', 'sum', or 'none'")
```

# 九、多标签分类 Loss

多标签分类中，一个样本可以同时属于多个类别。多标签分类不能使用 Softmax，因为 Softmax 表示类别互斥；多标签中每个标签都是独立二分类，因此应使用多个 logits + BCEWithLogitsLoss。

```python
model = nn.Linear(input_dim, num_labels)
loss_fn = nn.BCEWithLogitsLoss()
logits = model(x)
loss = loss_fn(logits, target.float())
# 推理
prob = torch.sigmoid(logits)
pred = (prob > 0.5).long()
```

| **项目**     | **要求**                     |
|--------------|------------------------------|
| logits shape | \[batch_size, num_labels\]   |
| target shape | \[batch_size, num_labels\]   |
| target dtype | float                        |
| target 内容  | 每个位置是 0 或 1            |
| 推理         | sigmoid(logits) 后按阈值判断 |

# 十、类别不平衡处理

类别不平衡时，普通 loss 可能偏向多数类。可以通过类别权重提升少数类样本的损失贡献。

## 10.1 CrossEntropyLoss 的 weight

```python
class_weight = torch.tensor([1.0, 2.0, 3.0])
loss_fn = nn.CrossEntropyLoss(weight=class_weight)
loss = loss_fn(logits, target)
```

## 10.2 BCEWithLogitsLoss 的 pos_weight

```python
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0]))
loss = loss_fn(logits, target.float())
```

pos_weight 用于增大正样本损失权重，使模型更重视正样本。多标签时可以为每个标签单独设置 pos_weight。

# 十一、reduction 与 ignore_index

| **reduction** | **含义**                          |
|---------------|-----------------------------------|
| mean          | 默认，对 loss 求平均              |
| sum           | 对 loss 求和                      |
| none          | 不聚合，返回每个样本或元素的 loss |

```python
loss_none = nn.CrossEntropyLoss(reduction="none")(logits, target)
loss_mean = nn.CrossEntropyLoss(reduction="mean")(logits, target)
loss_sum = nn.CrossEntropyLoss(reduction="sum")(logits, target)
```

ignore_index 用于忽略 padding 或无效标签，常用于 NLP 和语义分割。

```python
target = torch.tensor([1, 2, -100, 3])
loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
loss = loss_fn(logits, target)
```

# 十二、语义分割与语言模型中的 Loss

## 12.1 语义分割

```python
N, C, H, W = 2, 3, 64, 64
logits = torch.randn(N, C, H, W)
target = torch.randint(0, C, (N, H, W)).long()
loss = nn.CrossEntropyLoss()(logits, target)
```

注意：logits 是 \[N, C, H, W\]，target 是 \[N, H, W\]，target 不是 one-hot。

## 12.2 语言模型

```python
batch_size, seq_len, vocab_size = 2, 4, 10
logits = torch.randn(batch_size, seq_len, vocab_size)
target = torch.randint(0, vocab_size, (batch_size, seq_len)).long()
loss = nn.CrossEntropyLoss()(logits.reshape(-1, vocab_size), target.reshape(-1))
```

如果有 padding，可以使用 ignore_index=-100。

# 十三、KLDivLoss 与知识蒸馏

KLDivLoss 用于衡量两个概率分布之间的差异，常用于知识蒸馏、概率分布拟合和变分推断中的一部分。

```python
student_log_probs = torch.log_softmax(student_logits, dim=1)
teacher_probs = torch.softmax(teacher_logits, dim=1)
loss_fn = nn.KLDivLoss(reduction="batchmean")
loss = loss_fn(student_log_probs, teacher_probs)
```

注意：KLDivLoss 的 input 通常是 log_probs，target 通常是 probs。

# 十四、自定义 Loss

只要 loss 是由 Tensor 运算得到的，PyTorch 就可以自动求导。

```python
def custom_l1_l2_loss(pred, target, alpha=0.5):
    l1 = torch.abs(pred - target).mean()
    l2 = ((pred - target) ** 2).mean()
    return alpha * l1 + (1 - alpha) * l2
    loss = custom_l1_l2_loss(pred, target)
    loss.backward()
    class CustomLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = alpha
    def forward(self, pred, target):
        l1 = torch.abs(pred - target).mean()
        l2 = ((pred - target) ** 2).mean()
        return self.alpha * l1 + (1 - self.alpha) * l2
```

# 十五、完整训练示例

## 15.1 回归任务

```python
x = torch.randn(100, 3)
true_w = torch.tensor([[2.0], [-3.0], [1.5]])
y = x @ true_w + 0.5 + 0.1 * torch.randn(100, 1)
model = nn.Linear(3, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
for epoch in range(100):
    pred = model(x)
    loss = loss_fn(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## 15.2 二分类任务

```python
x = torch.randn(200, 2)
y = ((x[:, 0] + x[:, 1]) > 0).float().view(-1, 1)
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(100):
    logits = model(x)
    loss = loss_fn(logits, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## 15.3 多分类任务

```python
num_classes = 3
x = torch.randn(300, 2)
y = torch.randint(0, num_classes, (300,)).long()
model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, num_classes))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(100):
    logits = model(x)
    loss = loss_fn(logits, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## 15.4 多标签分类任务

```python
x = torch.randn(200, 4)
y = torch.randint(0, 2, (200, 3)).float()
model = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3))
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(100):
    logits = model(x)
    loss = loss_fn(logits, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

# 十六、常见错误总结

| **错误**                              | **错误写法**                        | **正确写法**                         |
|---------------------------------------|-------------------------------------|--------------------------------------|
| CrossEntropyLoss 前手动 Softmax       | softmax(logits) → CrossEntropyLoss  | logits → CrossEntropyLoss            |
| BCEWithLogitsLoss 前手动 Sigmoid      | sigmoid(logits) → BCEWithLogitsLoss | logits → BCEWithLogitsLoss           |
| CrossEntropyLoss 的 target 用 one-hot | target = \[\[1,0,0\],\[0,1,0\]\]    | target = \[0,1\].long()              |
| BCEWithLogitsLoss 的 target 用 long   | target.long()                       | target.float()                       |
| NLLLoss 直接输入 logits               | NLLLoss(logits, target)             | NLLLoss(log_softmax(logits), target) |

# 十七、Loss 选择速查表

| **任务**      | **输出 shape**     | **target shape** | **target 类型** | **推荐 loss**               |
|---------------|--------------------|------------------|-----------------|-----------------------------|
| 回归          | \[N,1\] 或 \[N,d\] | 同 pred          | float           | MSELoss                     |
| 鲁棒回归      | 同 pred            | 同 pred          | float           | HuberLoss / SmoothL1Loss    |
| 二分类        | \[N,1\]            | \[N,1\]          | float           | BCEWithLogitsLoss           |
| 二分类        | \[N,2\]            | \[N\]            | long            | CrossEntropyLoss            |
| 多分类        | \[N,C\]            | \[N\]            | long            | CrossEntropyLoss            |
| 多标签        | \[N,C\]            | \[N,C\]          | float           | BCEWithLogitsLoss           |
| 语义分割      | \[N,C,H,W\]        | \[N,H,W\]        | long            | CrossEntropyLoss            |
| 语言模型      | \[N,T,V\]          | \[N,T\]          | long            | reshape 后 CrossEntropyLoss |
| log 概率分类  | \[N,C\]            | \[N\]            | long            | NLLLoss                     |
| 分布拟合/蒸馏 | log_probs          | probs            | float           | KLDivLoss                   |

# 十八、面试高频问题

## 1. 什么是 loss 函数？

Loss 函数用于衡量模型预测结果和真实标签之间的差距，是模型训练的优化目标。训练时通过最小化 loss 来更新模型参数。

## 2. CrossEntropyLoss 为什么不需要先 Softmax？

因为 CrossEntropyLoss 内部已经包含 LogSoftmax 和 NLLLoss。直接输入 logits 更数值稳定。

## 3. torch 中 log(softmax(x)) 怎么稳定实现？

数学上 log_softmax(x) = x - log(sum(exp(x)))，工程上使用 x - logsumexp(x)。logsumexp 会先减最大值再计算指数和，从而避免 exp 溢出。

## 4. BCEWithLogitsLoss 为什么比 Sigmoid + BCELoss 更推荐？

BCEWithLogitsLoss 将 Sigmoid 和 BCE 合并在一起，并使用数值稳定实现，避免概率接近 0 或 1 时 log 计算不稳定。

## 5. NLLLoss 和 CrossEntropyLoss 的区别是什么？

NLLLoss 输入 log_probs，需要先做 LogSoftmax；CrossEntropyLoss 输入 logits，内部自动做 LogSoftmax + NLLLoss。

## 6. 多分类和多标签分类的 loss 有什么区别？

多分类是多个类别中选一个，类别互斥，用 CrossEntropyLoss；多标签是多个标签可同时成立，每个标签独立二分类，用 BCEWithLogitsLoss。

## 7. 回归任务为什么通常不加输出层激活？

因为回归任务通常需要输出任意连续值。如果加 Sigmoid 或 ReLU，会限制输出范围，影响拟合能力。

## 8. loss 越低模型一定越好吗？

不一定。训练集 loss 低只能说明对训练数据拟合好。如果验证集 loss 高，可能是过拟合。

# 十九、一页速记版

| **记忆点**        | **说明**                             |
|-------------------|--------------------------------------|
| Loss 定义         | 衡量预测值和真实标签差距             |
| 训练目标          | 最小化 loss                          |
| 回归              | MSELoss / L1Loss / HuberLoss         |
| 二分类            | BCEWithLogitsLoss，输出 1 个 logit   |
| 多分类            | CrossEntropyLoss，输出 C 个 logits   |
| 多标签            | BCEWithLogitsLoss，输出 C 个 logits  |
| NLLLoss           | 输入 log_probs，需要先 LogSoftmax    |
| CrossEntropyLoss  | 等价于 LogSoftmax + NLLLoss          |
| torch.log_softmax | 稳定形式是 x - logsumexp(x)          |
| BCEWithLogitsLoss | 等价于稳定版 Sigmoid + BCE           |
| 不要做            | CrossEntropyLoss 前手动 Softmax      |
| 不要做            | BCEWithLogitsLoss 前手动 Sigmoid     |
| target 类型       | CE 用 long 类别 id，BCE 用 float 0/1 |
| reduction         | mean / sum / none                    |
| ignore_index      | 忽略 padding 或无效标签              |

最终总结：

> 回归：MSELoss / L1Loss / HuberLoss
> 二分类：BCEWithLogitsLoss
> 多分类：CrossEntropyLoss
> 多标签分类：BCEWithLogitsLoss
> 已经是 log_probs：NLLLoss
> 分布拟合 / 知识蒸馏：KLDivLoss

掌握 loss 函数时，不要只记公式，更要明确任务类型、模型输出 shape、target shape、target dtype、loss 内部是否包含激活函数，以及训练和推理阶段的处理是否不同。

# 参考说明

本文中的 PyTorch 使用方式依据 torch.nn 常见接口整理，重点遵循官方文档中关于 CrossEntropyLoss、NLLLoss、BCEWithLogitsLoss 和 log_softmax 的推荐用法。

关键工程规则：CrossEntropyLoss 直接输入 logits；BCEWithLogitsLoss 直接输入 logits；NLLLoss 输入 log_probs；torch.log_softmax 使用稳定替代表达计算 log(softmax)。
