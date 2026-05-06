# Sigmoid 函数全面总结

## 1. Sigmoid 函数是什么？

Sigmoid 函数是深度学习中最经典的非线性激活函数之一。它可以把任意实数输入映射到 \((0,1)\) 区间，因此常被用来表示概率。

Sigmoid 函数定义为：

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

其中：

- \(x\) 是输入，可以是任意实数；
- \(\sigma(x)\) 是输出，范围在 \((0,1)\) 之间；
- \(e\) 是自然常数。

当输入为 0 时：

$$
\sigma(0)=\frac{1}{1+e^0}=\frac{1}{2}=0.5
$$

当 \(x\to +\infty\) 时：

$$
\sigma(x)\to 1
$$

当 \(x\to -\infty\) 时：

$$
\sigma(x)\to 0
$$

所以 Sigmoid 的作用可以理解为：

> 把一个不受范围限制的实数压缩成一个 0 到 1 之间的数。

---

## 2. 为什么叫 Sigmoid？

Sigmoid 这个名字来自英文单词 **sigmoid**，意思是“像 S 形的”。

Sigmoid 函数的图像是一条平滑的 S 形曲线：

- 左侧逐渐接近 0；
- 中间在 \(x=0\) 附近上升最快；
- 右侧逐渐接近 1。

因此它被称为 Sigmoid 函数。

直观上：

$$
x\to -\infty,\quad \sigma(x)\to 0
$$

$$
x=0,\quad \sigma(x)=0.5
$$

$$
x\to +\infty,\quad \sigma(x)\to 1
$$

---

## 3. Sigmoid 的导数

Sigmoid 的导数有一个非常简洁的形式：

$$
\sigma'(x)=\sigma(x)(1-\sigma(x))
$$

这个公式在反向传播中非常重要，因为它可以直接利用 Sigmoid 的输出结果计算梯度。

当 \(\sigma(x)=0.5\) 时，导数最大：

$$
\sigma'(x)=0.5(1-0.5)=0.25
$$

因此 Sigmoid 的最大梯度只有 0.25。

这也是它在深层网络隐藏层中容易导致梯度消失的一个重要原因。

---

## 4. Sigmoid 的主要特点

| 特点 | 说明 |
|---|---|
| 输出范围 | \((0,1)\) |
| 是否单调 | 单调递增 |
| 是否平滑 | 平滑、处处可导 |
| 是否零中心 | 否，输出始终为正 |
| 是否容易饱和 | 是，输入很大或很小时梯度接近 0 |
| 常见用途 | 二分类输出层、门控结构 |

Sigmoid 的核心特点是：

1. **输出可以解释为概率**，因为输出范围在 \((0,1)\)；
2. **函数平滑可导**，适合梯度下降；
3. **中点清晰**，\(x=0\) 时输出为 0.5；
4. **两端饱和**，输入很大或很小时梯度接近 0。

---

## 5. Sigmoid 的优点

### 5.1 输出范围适合概率解释

Sigmoid 输出范围是：

$$
0<\sigma(x)<1
$$

这正好符合概率的范围，因此可以把输出解释为某个事件发生的概率。

例如二分类中：

$$
p=\sigma(z)=P(y=1|x)
$$

表示样本属于正类的概率。

### 5.2 函数平滑可导

Sigmoid 是连续、平滑、处处可导的函数，因此适合基于梯度的优化方法。

### 5.3 导数形式简单

Sigmoid 的导数为：

$$
\sigma'(x)=\sigma(x)(1-\sigma(x))
$$

这个形式简洁，便于反向传播计算。

### 5.4 适合门控结构

在 LSTM、GRU 等循环神经网络中，Sigmoid 常用于门控机制。

因为门控需要一个 \((0,1)\) 之间的值来表示“通过多少信息”：

- 接近 0：几乎不通过；
- 接近 1：几乎全部通过；
- 介于中间：部分通过。

---

## 6. Sigmoid 的缺点

### 6.1 容易梯度消失

当输入很大或很小时，Sigmoid 输出会接近 1 或 0。

此时导数：

$$
\sigma'(x)=\sigma(x)(1-\sigma(x))
$$

会非常接近 0。

例如：

$$
\sigma(10)\approx 0.99995
$$

$$
\sigma'(10)\approx 0.00005
$$

这意味着梯度非常小。

在深层网络中，反向传播需要链式相乘，如果每一层梯度都小于 1，梯度会越来越小，最终导致前面层几乎无法更新。

这就是 **梯度消失**。

### 6.2 输出不是零中心

Sigmoid 的输出范围是：

$$
(0,1)
$$

输出始终为正，不是以 0 为中心。

这会导致后一层输入整体偏正，可能使参数更新方向不够理想，训练变慢。

相比之下，Tanh 的输出范围是：

$$
(-1,1)
$$

它是零中心的。

### 6.3 指数计算成本较高

Sigmoid 需要计算指数：

$$
e^{-x}
$$

相比 ReLU：

$$
\operatorname{ReLU}(x)=\max(0,x)
$$

计算成本更高。

虽然在现代硬件中这个问题通常不是最主要瓶颈，但在大规模模型中仍然需要考虑。

---

## 7. Sigmoid 适合什么任务？

Sigmoid 最适合以下场景：

| 场景 | 是否适合 | 原因 |
|---|---|---|
| 二分类输出层 | 适合 | 输出可解释为正类概率 |
| 多标签分类 | 适合 | 每个标签独立使用一个 Sigmoid |
| LSTM/GRU 门控 | 适合 | 输出 \((0,1)\)，可表示信息通过比例 |
| 深层网络隐藏层 | 一般不推荐 | 容易梯度消失、非零中心 |
| 多分类互斥任务 | 不推荐单独使用 | 更适合用 Softmax |

现代深度学习中，Sigmoid 更多用于：

1. **二分类输出层**；
2. **多标签分类输出层**；
3. **门控结构**。

而在隐藏层中，通常更常用：

$$
\operatorname{ReLU},\quad \operatorname{GELU},\quad \operatorname{SiLU},\quad \operatorname{LeakyReLU}
$$

---

## 8. 为什么 Sigmoid 适合二分类？

二分类任务的标签通常是：

$$
y\in\{0,1\}
$$

例如：

| 任务 | \(y=1\) | \(y=0\) |
|---|---|---|
| 垃圾邮件检测 | 是垃圾邮件 | 不是垃圾邮件 |
| 疾病预测 | 患病 | 未患病 |
| 点击率预测 | 点击 | 未点击 |
| 图像检测 | 有目标 | 无目标 |

神经网络通常先输出一个任意实数：

$$
z=f(x)
$$

这个 \(z\) 叫做 **logit**。

但是二分类需要的是概率：

$$
P(y=1|x)
$$

概率必须在 \([0,1]\) 之间，而 logit \(z\) 可以是任意实数。

Sigmoid 正好可以把 logit 转成概率：

$$
p=\sigma(z)=P(y=1|x)
$$

于是：

$$
P(y=0|x)=1-p
$$

所以二分类中只需要预测一个概率 \(p\)，另一个类别的概率自然就是 \(1-p\)。

---

## 9. 为什么阈值通常是 0.5？

因为：

$$
\sigma(0)=0.5
$$

所以：

$$
z>0\Rightarrow \sigma(z)>0.5
$$

$$
z<0\Rightarrow \sigma(z)<0.5
$$

因此默认情况下：

- \(p>0.5\)：预测为正类；
- \(p\le 0.5\)：预测为负类。

也可以直接根据 logit 判断：

$$
\sigma(z)>0.5 \Longleftrightarrow z>0
$$

所以推理时：

```python
preds = (logits > 0).long()
```

等价于：

```python
probs = torch.sigmoid(logits)
preds = (probs > 0.5).long()
```

不过，阈值不一定必须是 0.5。

在疾病筛查、欺诈检测、风控等任务中，通常会根据 Precision、Recall、F1、ROC-AUC、PR-AUC 或业务风险调整阈值。

---

## 10. Sigmoid 和伯努利分布的关系

伯努利分布描述的是一次只有两种结果的随机实验。

随机变量：

$$
Y\in\{0,1\}
$$

如果：

$$
P(Y=1)=p
$$

那么：

$$
P(Y=0)=1-p
$$

记作：

$$
Y\sim \operatorname{Bernoulli}(p)
$$

伯努利分布的概率质量函数是：

$$
P(Y=y)=p^y(1-p)^{1-y},\quad y\in\{0,1\}
$$

当 \(y=1\) 时：

$$
P(Y=1)=p
$$

当 \(y=0\) 时：

$$
P(Y=0)=1-p
$$

二分类标签本质上就是伯努利随机变量。

模型通过 Sigmoid 输出：

$$
p=\sigma(z)
$$

这个 \(p\) 就是伯努利分布的参数。

因此可以说：

> 二分类模型不是只在预测一个类别，而是在预测一个伯努利分布的参数 \(p\)。

---

## 11. Sigmoid 和逻辑回归的关系

逻辑回归是二分类中最经典的线性模型。

它先计算线性输出：

$$
z=w^Tx+b
$$

然后通过 Sigmoid 转换成概率：

$$
p=\sigma(z)=\frac{1}{1+e^{-(w^Tx+b)}}
$$

所以逻辑回归可以理解为：

> 线性模型 + Sigmoid。

虽然名字叫“回归”，但逻辑回归主要用于分类。

逻辑回归输出的是正类概率：

$$
P(y=1|x)=\sigma(w^Tx+b)
$$

---

## 12. Sigmoid 和 log-odds / logit 的关系

逻辑回归不是直接假设概率 \(p\) 是线性的。

也就是说，它不是假设：

$$
p=w^Tx+b
$$

因为右侧可以小于 0 或大于 1，不符合概率范围。

逻辑回归真正假设的是：

$$
\log\frac{p}{1-p}=w^Tx+b
$$

其中：

$$
\frac{p}{1-p}
$$

叫做 **odds**，也就是“几率”，表示正类概率和负类概率的比值。

而：

$$
\log\frac{p}{1-p}
$$

叫做 **log-odds**，也就是“对数几率”。

在逻辑回归中：

$$
z=w^Tx+b
$$

这个 \(z\) 也叫 **logit**。

因此：

$$
\operatorname{logit}=\operatorname{log\text{-}odds}
$$

从：

$$
\log\frac{p}{1-p}=z
$$

可以解出：

$$
p=\frac{1}{1+e^{-z}}
$$

这正是 Sigmoid 函数。

所以 Sigmoid 不是随便选出来的，它是从 log-odds 线性建模自然推导出来的。

---

## 13. Sigmoid 和二元交叉熵的关系

二分类中常用的损失函数是 **二元交叉熵**，英文是 **Binary Cross Entropy，BCE**。

公式为：

$$
L=-[y\log p+(1-y)\log(1-p)]
$$

其中：

- \(y\in\{0,1\}\)：真实标签；
- \(p=\sigma(z)\)：模型预测为正类的概率。

如果真实标签是正类，即 \(y=1\)，则：

$$
L=-\log p
$$

此时模型希望 \(p\) 越接近 1 越好。

如果真实标签是负类，即 \(y=0\)，则：

$$
L=-\log(1-p)
$$

此时模型希望 \(p\) 越接近 0 越好。

从伯努利分布角度看：

$$
P(Y=y)=p^y(1-p)^{1-y}
$$

取负对数似然：

$$
-\log P(Y=y)
$$

得到：

$$
L=-[y\log p+(1-y)\log(1-p)]
$$

这就是二元交叉熵。

因此：

> 二元交叉熵本质上来自伯努利分布的最大似然估计。

---

## 14. 为什么推荐 BCEWithLogitsLoss？

在 PyTorch 中，二分类训练时推荐使用：

```python
loss_fn = torch.nn.BCEWithLogitsLoss()
loss = loss_fn(logits, labels)
```

而不是：

```python
probs = torch.sigmoid(logits)
loss = torch.nn.BCELoss()(probs, labels)
```

原因是 `BCEWithLogitsLoss` 内部已经把：

```text
Sigmoid + Binary Cross Entropy
```

合并成了一个数值稳定的实现。

也就是说，训练时模型直接输出 logits，不需要手动加 Sigmoid。

推荐方式：

```python
logits = model(x)
loss = torch.nn.BCEWithLogitsLoss()(logits, labels.float())
```

推理时才使用 Sigmoid：

```python
probs = torch.sigmoid(logits)
preds = (probs > 0.5).long()
```

---

## 15. 构建二分类神经网络的主线设计

构建二分类神经网络时，主线如下：

```text
输入特征
  ↓
隐藏层：Linear / Conv / Transformer 等
  ↓
隐藏层激活：ReLU / GELU / SiLU 等
  ↓
最后一层：Linear(hidden_dim, 1)
  ↓
输出一个 logit
  ↓
训练：BCEWithLogitsLoss(logits, labels)
  ↓
推理：Sigmoid(logits) 得到正类概率
  ↓
根据阈值判断类别
```

核心设计原则：

1. 最后一层输出 **1 个 logit**；
2. 训练时 **不手动加 Sigmoid**；
3. 损失函数使用 **BCEWithLogitsLoss**；
4. 推理时再用 **Sigmoid** 得到概率；
5. 默认阈值为 0.5，但可根据业务调整。

---

## 16. PyTorch 二分类网络示例

```python
import torch
import torch.nn as nn


class BinaryClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.2):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        logits = self.net(x)
        return logits
```

训练代码：

```python
model = BinaryClassifier(input_dim=20)

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

for x, y in train_loader:
    logits = model(x)
    y = y.float().view(-1, 1)

    loss = loss_fn(logits, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

推理代码：

```python
model.eval()

with torch.no_grad():
    logits = model(x)
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).long()
```

也可以直接用 logits 判断：

```python
preds = (logits > 0).long()
```

因为：

$$
\sigma(z)>0.5 \Longleftrightarrow z>0
$$

---

## 17. 单输出和双输出的选择

二分类有两种常见输出设计。

### 17.1 单 logit 方案

最后一层：

```python
nn.Linear(hidden_dim, 1)
```

损失函数：

```python
nn.BCEWithLogitsLoss()
```

标签格式：

```text
float 类型，shape 通常为 [batch_size, 1]
```

这是标准二分类最推荐的方式。

### 17.2 双 logits 方案

最后一层：

```python
nn.Linear(hidden_dim, 2)
```

损失函数：

```python
nn.CrossEntropyLoss()
```

标签格式：

```text
long 类型，shape 通常为 [batch_size]
```

这种方式相当于把二分类当成两类多分类处理。

| 方案 | 输出层 | Loss | 标签格式 | 推荐程度 |
|---|---|---|---|---|
| 单 logit | `Linear(hidden, 1)` | `BCEWithLogitsLoss` | float，`[B,1]` | 最推荐 |
| 双 logits | `Linear(hidden, 2)` | `CrossEntropyLoss` | long，`[B]` | 可用 |

一般来说，二分类优先选择：

```text
单 logit + BCEWithLogitsLoss
```

---

## 18. 类别不平衡怎么办？

如果二分类中正负样本比例差距很大，例如：

```text
负样本 9900 个
正样本 100 个
```

模型可能倾向于全部预测为负类。

这时可以使用 `pos_weight` 增大正类损失权重：

```python
num_negative = 9900
num_positive = 100

pos_weight = torch.tensor([num_negative / num_positive])
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
```

也可以配合：

- 重采样；
- 阈值调整；
- Focal Loss；
- PR-AUC 作为评价指标。

---

## 19. 二分类常见评价指标

二分类任务不应只看 Accuracy，尤其是类别不平衡时。

常见指标包括：

| 指标 | 含义 |
|---|---|
| Accuracy | 总体预测正确比例 |
| Precision | 预测为正的样本中有多少是真的正 |
| Recall | 真实正样本中有多少被找出来 |
| F1 | Precision 和 Recall 的综合 |
| ROC-AUC | 不同阈值下的整体排序能力 |
| PR-AUC | 类别不平衡时更有参考价值 |

如果正样本很少，模型全部预测负类也可能有很高 Accuracy，但 Recall 为 0。

因此二分类任务通常需要结合多个指标综合判断。

---

## 20. 常见错误总结

| 错误做法 | 问题 |
|---|---|
| 最后一层加 Sigmoid 后再用 `BCEWithLogitsLoss` | 重复做 Sigmoid |
| 使用 `BCELoss` 但输入 logits | `BCELoss` 需要概率输入 |
| 标签是 int，没有转 float | BCE 系列损失通常需要浮点标签 |
| 输出 shape 是 `[B,1]`，标签 shape 是 `[B]` | 可能发生广播或 shape 不匹配 |
| 隐藏层大量使用 Sigmoid | 容易梯度消失 |
| 类别不平衡时只看 Accuracy | 指标可能严重误导 |
| 推理时直接把 logit 和 0.5 比 | 如果用 logit，应和 0 比；如果用概率，才和 0.5 比 |

---

## 21. Sigmoid 与相关知识点的完整关系图

```text
Sigmoid 函数
    ↓
把任意实数压缩到 (0,1)
    ↓
输出可解释为概率
    ↓
适合二分类输出
    ↓
二分类标签 y ∈ {0,1}
    ↓
对应伯努利分布 Bernoulli(p)
    ↓
模型预测 p = P(y=1|x)
    ↓
逻辑回归使用 z = w^T x + b
    ↓
z 是 logit，也就是 log-odds
    ↓
log-odds = log(p / (1 - p))
    ↓
p = sigmoid(z)
    ↓
训练时使用 Binary Cross Entropy
    ↓
工程中推荐 BCEWithLogitsLoss
```

---

## 22. 一页速记版

| 记忆点 | 内容 |
|---|---|
| Sigmoid 公式 | \(\sigma(x)=\frac{1}{1+e^{-x}}\) |
| 输出范围 | \((0,1)\) |
| 图像形状 | S 形曲线 |
| 导数 | \(\sigma'(x)=\sigma(x)(1-\sigma(x))\) |
| 最大梯度 | 0.25 |
| 主要用途 | 二分类输出层、门控结构、多标签分类 |
| 主要缺点 | 梯度消失、非零中心、指数计算成本 |
| 二分类含义 | \(p=\sigma(z)=P(y=1|x)\) |
| 负类概率 | \(P(y=0|x)=1-p\) |
| 逻辑回归 | \(P(y=1|x)=\sigma(w^Tx+b)\) |
| logit | 模型输出的原始实数分数 |
| log-odds | \(\log\frac{p}{1-p}\) |
| 伯努利分布 | \(Y\sim \operatorname{Bernoulli}(p)\) |
| BCE | \(L=-[y\log p+(1-y)\log(1-p)]\) |
| PyTorch 推荐 | `BCEWithLogitsLoss` |
| 二分类网络输出层 | `nn.Linear(hidden_dim, 1)` |
| 推理概率 | `torch.sigmoid(logits)` |
| 默认分类阈值 | 概率 0.5 或 logit 0 |

---

## 23. 总结

Sigmoid 是一个把任意实数映射到 \((0,1)\) 区间的 S 形函数，因此它天然适合表示概率。

在二分类任务中，模型通常先输出一个 logit：

$$
z=f(x)
$$

再通过 Sigmoid 得到正类概率：

$$
p=\sigma(z)=P(y=1|x)
$$

从概率建模角度看，二分类标签服从伯努利分布：

$$
Y\sim \operatorname{Bernoulli}(p)
$$

从逻辑回归角度看，模型假设 log-odds 是输入特征的线性函数：

$$
\log\frac{p}{1-p}=w^Tx+b
$$

把这个式子反解，就得到 Sigmoid。

从损失函数角度看，对伯努利分布做最大似然估计，取负对数似然，就得到二元交叉熵：

$$
L=-[y\log p+(1-y)\log(1-p)]
$$

因此，Sigmoid、伯努利分布、逻辑回归、log-odds、二元交叉熵并不是孤立概念，而是二分类概率建模中的一条完整链路。

构建二分类神经网络时，最推荐的工程主线是：

```text
隐藏层使用 ReLU / GELU / SiLU
最后一层输出 1 个 logit
训练时使用 BCEWithLogitsLoss
推理时使用 Sigmoid 得到概率
根据阈值输出类别
```

一句话概括：

> Sigmoid 的本质作用是把模型输出的 logit 转换成正类概率，它是二分类神经网络、逻辑回归和二元交叉熵之间的关键桥梁。

