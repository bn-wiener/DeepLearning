# 深度学习常见激活函数

## 一、激活函数总述

1. **激活函数定义**：激活函数是作用在线性变换 $z = Wx + b$ 之后的非线性函数 $a = f(z)$。
2. **核心作用**：引入非线性表达能力；改善梯度传播；配合输出层满足任务约束；影响训练速度与稳定性。
3. **为什么需要激活函数**：若没有激活函数，多层线性网络可合并为单层线性变换，表达能力有限。
4. **选择主线**：先区分“隐藏层激活函数”和“输出层激活函数”，再结合任务、梯度稳定性、计算效率进行选择。

## 二、常见激活函数分类

1. **饱和型激活函数**：Sigmoid、Tanh。特点是输入过大或过小时梯度接近 0，容易出现梯度消失。
2. **非饱和型激活函数**：ReLU、Leaky ReLU、PReLU。特点是主要区间内梯度较稳定，更适合深层网络。
3. **平滑型激活函数**：ELU、Softplus、GELU、SiLU / Swish。特点是更平滑，在现代网络中较常见。
4. **输出层激活函数**：Sigmoid、Softmax、Linear。需要与任务类型和损失函数匹配。

## 三、常见激活函数详解（含函数图像）

### 1. Sigmoid

公式：

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

输出范围：$(0, 1)$

特点：

- 连续、平滑、处处可导。
- 输出可直接解释为概率。
- 不是零中心，输出均为正值。

优点：

- 非常适合二分类输出层。
- 在门控结构中常用，如 LSTM / GRU 的门控。

缺点：

- 输入绝对值较大时进入饱和区，梯度接近 0，容易梯度消失。
- 非零中心，可能影响优化效率。
- 隐藏层大规模使用时训练较慢。

常见用途：二分类输出层；RNN / LSTM / GRU 门控。

函数图像：

![图：1. Sigmoid 的函数曲线](../../asserts/activation_functions/activation_functions_summary/activation_functions_assets/image1.png)

### 2. Tanh

公式：

$$
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

输出范围：$(-1, 1)$

特点：

- 连续、平滑、处处可导。
- 零中心，相比 Sigmoid 更利于优化。
- 仍会在大输入时饱和。

优点：

- 比 Sigmoid 更适合作为隐藏状态的变换函数。
- 输出带正负，表达更自然。

缺点：

- 依然容易梯度消失。
- 深层网络隐藏层中已不常作为默认选择。

常见用途：RNN / LSTM / GRU 中的状态更新。

函数图像：

![图：2. Tanh 的函数曲线](../../asserts/activation_functions/activation_functions_summary/activation_functions_assets/image2.png)

### 3. ReLU

公式：

$$
\operatorname{ReLU}(x) = \max(0, x)
$$

输出范围：$[0, +\infty)$

特点：

- 分段线性，计算极其简单。
- 正半轴梯度为 1，缓解梯度消失。
- 在 $x=0$ 处不可导，但工程上可用次梯度。

优点：

- 训练速度快，计算代价低。
- 在深层网络中效果稳定，应用最广。

缺点：

- 负半轴梯度为 0，可能出现 dead ReLU。
- 输出非零中心。

常见用途：MLP、CNN 隐藏层默认首选。

函数图像：

![图：3. ReLU 的函数曲线](../../asserts/activation_functions/activation_functions_summary/activation_functions_assets/image3.png)

### 4. Leaky ReLU

公式：

$$
\operatorname{LeakyReLU}(x) =
\begin{cases}
x, & x > 0 \\
\alpha x, & x \le 0
\end{cases}
$$

其中 $\alpha$ 常取 0.01。

输出范围：$(-\infty, +\infty)$

特点：

- 是 ReLU 的改进版。
- 负半轴保留一个很小的斜率。

优点：

- 缓解 dead ReLU 问题。
- 仍然计算简单。

缺点：

- 需要人为设定 $\alpha$。
- 不同任务下 $\alpha$ 不一定最优。

常见用途：当 ReLU 死亡现象明显时可替代 ReLU。

函数图像：

![图：4. Leaky ReLU 的函数曲线](../../asserts/activation_functions/activation_functions_summary/activation_functions_assets/image4.png)

### 5. PReLU

公式：

$$
\operatorname{PReLU}(x) =
\begin{cases}
x, & x > 0 \\
\alpha x, & x \le 0
\end{cases}
$$

其中 $\alpha$ 为可学习参数。

输出范围：$(-\infty, +\infty)$

特点：

- Leaky ReLU 的可学习版本。
- 负半轴斜率可由模型自适应学习。

优点：

- 更灵活，可能比固定 $\alpha$ 的 Leaky ReLU 更合适。
- 缓解 dead ReLU。

缺点：

- 引入额外参数。
- 在小数据集上可能带来轻微过拟合风险。

常见用途：较深图像模型中有时使用。

函数图像：

![图：5. PReLU 的函数曲线](../../asserts/activation_functions/activation_functions_summary/activation_functions_assets/image5.png)

### 6. ELU

公式：

$$
\operatorname{ELU}(x) =
\begin{cases}
x, & x > 0 \\
\alpha(e^x - 1), & x \le 0
\end{cases}
$$

其中 $\alpha$ 常取 1。

输出范围：$(-\alpha, +\infty)$

特点：

- 负半轴平滑，不像 ReLU 那样直接截断为 0。
- 输出均值更容易接近 0。

优点：

- 一定程度上缓解 dead ReLU。
- 负半轴更平滑。

缺点：

- 指数运算带来更高计算代价。
- 工程上使用频率低于 ReLU / GELU。

常见用途：希望使用平滑负半轴时。

函数图像：

![图：6. ELU 的函数曲线](../../asserts/activation_functions/activation_functions_summary/activation_functions_assets/image6.png)

### 7. Softplus

公式：

$$
\operatorname{Softplus}(x) = \ln(1 + e^x)
$$

输出范围：$(0, +\infty)$

特点：

- 可看作 ReLU 的平滑版本。
- 处处可导。

优点：

- 平滑，数值较稳定。
- 适合要求输出为正值的场景。

缺点：

- 计算开销比 ReLU 大。
- 很多场景下并不比 ReLU 明显更优。

常见用途：需要正值输出或希望使用平滑正激活时。

函数图像：

![图：7. Softplus 的函数曲线](../../asserts/activation_functions/activation_functions_summary/activation_functions_assets/image7.png)

### 8. GELU

公式（常用近似）：

$$
\operatorname{GELU}(x) \approx 0.5x \left[1 + \tanh\left(\sqrt{\frac{2}{\pi}}(x + 0.044715x^3)\right)\right]
$$

输出范围：$(-\infty, +\infty)$

特点：

- 平滑，不像 ReLU 那样硬截断。
- 对输入做“概率式门控”。
- 现代 Transformer 中非常常用。

优点：

- 在 NLP 和 Transformer 架构中表现优秀。
- 比 ReLU 更平滑，梯度传播更柔和。

缺点：

- 计算比 ReLU 更复杂。
- 在简单小模型中优势未必明显。

常见用途：BERT、GPT、ViT 等 Transformer 架构。

函数图像：

![图：8. GELU 的函数曲线](../../asserts/activation_functions/activation_functions_summary/activation_functions_assets/image8.png)

### 9. SiLU / Swish

公式：

$$
\operatorname{SiLU}(x) = x \cdot \sigma(x)
$$

输出范围：$(-\infty, +\infty)$

特点：

- 平滑、非单调。
- 与 GELU 思想接近。

优点：

- 现代网络中表现较好。
- 在一些视觉模型中效果稳定。

缺点：

- 比 ReLU 计算更复杂。
- 理论直观性不如 ReLU 简单。

常见用途：EfficientNet、ConvNeXt、部分现代网络结构。

函数图像：

![图：9. SiLU / Swish 的函数曲线](../../asserts/activation_functions/activation_functions_summary/activation_functions_assets/image9.png)

## 四、输出层激活函数整理

### 1. Sigmoid（输出层）

适用任务：二分类、多标签分类。

说明：当模型输出一个 logit 时，可通过 Sigmoid 将其映射到 0 到 1 的概率区间。

### 2. Softmax

公式：

$$
\operatorname{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}
$$

适用任务：多分类。

特点：将一组 logits 归一化为概率分布，每个类别概率在 0 到 1 之间，且总和为 1。

注意：Softmax 是向量函数，不是单变量单输出函数，因此通常不单独绘制标准一元函数图像。

### 3. Linear / Identity

适用任务：回归。

说明：输出层不加激活，直接输出连续值，便于学习任意实数范围。

## 五、隐藏层与输出层的选择建议

| 场景 | 推荐激活函数 | 原因 | 备注 |
|---|---|---|---|
| 普通 MLP 隐藏层 | ReLU / GELU | 简单高效或更平滑 | 默认优先 ReLU |
| CNN 隐藏层 | ReLU / Leaky ReLU | 计算高效，工程成熟 | ReLU 最常见 |
| Transformer | GELU / SiLU | 平滑、现代架构常用 | BERT / GPT 常见 GELU |
| RNN 门控 | Sigmoid | 输出 0~1，便于控制门 | 如输入门、遗忘门 |
| RNN 状态更新 | Tanh | 输出 -1~1，适合状态表达 | LSTM / GRU 常见 |
| 二分类输出层 | Sigmoid | 输出概率 | 常配 BCEWithLogitsLoss |
| 多分类输出层 | Softmax | 输出类别分布 | 常配 CrossEntropyLoss |
| 多标签输出层 | 多个 Sigmoid | 各标签独立 | 不可用 Softmax |
| 回归输出层 | Linear | 直接输出连续值 | 通常不加激活 |

注意：在 PyTorch 中，`nn.CrossEntropyLoss` 通常直接接收 logits，不要先手动 Softmax；`nn.BCEWithLogitsLoss` 通常直接接收 logits，不要先手动 Sigmoid。

## 六、激活函数与梯度问题

1. **梯度消失**：常见于 Sigmoid、Tanh 以及较深网络中。原因是反向传播时多层小梯度相乘导致梯度趋近 0。
2. **梯度爆炸**：虽然不完全由激活函数引起，但激活、初始化、学习率、网络深度都会共同影响。
3. **dead ReLU**：若神经元长期落在负半轴，输出恒为 0，梯度也为 0，参数几乎不再更新。
4. **缓解方法**：合理初始化（如 Kaiming / Xavier）、使用归一化层（BN / LN）、残差连接、梯度裁剪、合适学习率、将 ReLU 替换为 Leaky ReLU / GELU 等。

## 七、常见激活函数对比总结表

| 函数 | 输出范围 | 是否易饱和 | 主要优点 | 主要缺点 | 常见场景 |
|---|---|---|---|---|---|
| Sigmoid | $(0,1)$ | 是 | 概率解释明确 | 梯度消失、非零中心 | 二分类输出、门控 |
| Tanh | $(-1,1)$ | 是 | 零中心 | 仍有梯度消失 | RNN 状态 |
| ReLU | $[0,+\infty)$ | 否（正半轴） | 简单高效 | dead ReLU | MLP、CNN |
| Leaky ReLU | $(-\infty,+\infty)$ | 否 | 缓解 dead ReLU | 需设 $\alpha$ | ReLU 改进 |
| PReLU | $(-\infty,+\infty)$ | 否 | 负斜率可学习 | 多参数 | 图像模型 |
| ELU | $(-\alpha,+\infty)$ | 弱饱和 | 负半轴平滑 | 计算较慢 | 平滑激活 |
| Softplus | $(0,+\infty)$ | 弱饱和 | 平滑、处处可导 | 较慢 | 正值输出 |
| GELU | $(-\infty,+\infty)$ | 否 | 平滑、Transformer 常用 | 计算复杂 | BERT / GPT / ViT |
| SiLU | $(-\infty,+\infty)$ | 否 | 平滑、表现好 | 计算复杂 | 现代网络 |

## 八、面试高频问题总结（含参考答案）

### 1. 什么是激活函数？为什么神经网络需要激活函数？

参考答案：激活函数是作用在线性变换 $z=Wx+b$ 之后的非线性函数。它的核心作用是给网络引入非线性表达能力。如果没有激活函数，多层网络可以合并成一个线性变换，网络再深也无法表达复杂非线性关系。

### 2. 为什么没有激活函数，多层网络仍然等价于线性模型？

参考答案：因为多层线性变换的复合仍然是线性变换。例如：

$$
y = W_2(W_1x+b_1)+b_2 = (W_2W_1)x + (W_2b_1+b_2)
$$

本质上仍可写成 $y=Wx+b$。

### 3. Sigmoid 的优缺点是什么？为什么不适合作为深层网络的隐藏层激活函数？

参考答案：Sigmoid 输出在 0 到 1 之间，适合表示概率，因此常用于二分类输出层和门控结构。但它有两个明显问题：一是输入绝对值较大时会进入饱和区，梯度非常小，容易导致梯度消失；二是输出不是零中心，会使优化效率变差。因此不适合作为深层隐藏层的默认激活函数。

### 4. Tanh 和 Sigmoid 有什么区别？

参考答案：两者都属于饱和型激活函数，都可能导致梯度消失。不同点在于 Tanh 的输出范围是 -1 到 1，是零中心，而 Sigmoid 的输出范围是 0 到 1，不是零中心。一般来说，Tanh 作为隐藏层激活函数会比 Sigmoid 更好一些。

### 5. ReLU 为什么常用？

参考答案：ReLU 计算简单，正半轴梯度恒为 1，能够有效缓解梯度消失，因此训练速度快、工程实现简单，在 MLP 和 CNN 中应用最广。

### 6. 什么是 dead ReLU？如何解决？

参考答案：dead ReLU 指某些神经元长期落在负半轴，输出一直为 0，梯度也为 0，导致参数基本不再更新。常见解决方法包括：降低学习率、改用 Leaky ReLU 或 PReLU、改善初始化、加入 BatchNorm / LayerNorm 等。

### 7. ReLU 在 $x=0$ 处不可导，为什么仍然能在深度学习中使用？

参考答案：深度学习训练并不要求函数在所有点都严格可导，只要几乎处处可导即可。ReLU 只在单个点 $x=0$ 处不可导，这对整体优化几乎没有实质影响。工程上可在 $x=0$ 处指定一个次梯度。

### 8. Leaky ReLU 和 PReLU 有什么区别？

参考答案：二者都在负半轴保留了非零斜率。区别在于 Leaky ReLU 的负半轴斜率 $\alpha$ 是人工设定的常数，而 PReLU 的 $\alpha$ 是可学习参数，因此更灵活，但也会引入额外参数。

### 9. GELU 为什么常用于 Transformer？

参考答案：GELU 是平滑激活函数，对输入不是简单硬截断，而是更柔和地进行门控，在 Transformer 这样的现代架构中表现通常优于简单 ReLU，因此 BERT、GPT、ViT 等模型中常见 GELU。

### 10. SiLU / Swish 和 GELU 有什么相似点？

参考答案：二者都属于平滑激活函数，都比 ReLU 更柔和，并且在现代网络中经常表现较好。它们都不是简单的阈值截断，而是对输入进行平滑门控。

### 11. 二分类、多分类、多标签分类的输出层激活函数分别怎么选？

参考答案：二分类通常使用一个 logit 配合 Sigmoid；多分类使用多个 logits 配合 Softmax；多标签分类中各标签彼此独立，因此通常使用多个 Sigmoid，而不能用 Softmax。

### 12. 为什么 CrossEntropyLoss 前通常不要手动加 Softmax？

参考答案：因为 PyTorch 的 `CrossEntropyLoss` 内部已经集成了 `LogSoftmax` 与 `NLLLoss`，直接输入 logits 更数值稳定。如果先手动 Softmax，反而可能带来数值不稳定并重复计算。

### 13. 为什么 BCEWithLogitsLoss 前通常不要手动加 Sigmoid？

参考答案：因为 `BCEWithLogitsLoss` 内部已经把 Sigmoid 和二元交叉熵做了数值稳定实现。直接输入 logits 更稳定，也更符合框架设计。

### 14. 什么是饱和激活函数和非饱和激活函数？

参考答案：饱和激活函数指输入取值很大或很小时，输出趋于某个固定范围边界，梯度接近 0，例如 Sigmoid 和 Tanh。非饱和激活函数在主要工作区间内梯度不会快速衰减，例如 ReLU、Leaky ReLU、GELU、SiLU。

### 15. 隐藏层激活函数一般怎么选？

参考答案：普通 MLP 和 CNN 常优先考虑 ReLU；如果担心 dead ReLU，可换 Leaky ReLU；Transformer 通常使用 GELU 或 SiLU；RNN 门控使用 Sigmoid，状态更新常用 Tanh。

## 九、可直接背诵的一页总结

1. 激活函数的本质：在线性变换后加入非线性。
2. 没有激活函数，多层网络仍等价于线性模型。
3. Sigmoid：适合二分类输出层，不适合深层隐藏层。
4. Tanh：零中心，但仍会梯度消失。
5. ReLU：默认首选，简单高效，但可能 dead ReLU。
6. Leaky ReLU / PReLU：用于缓解 dead ReLU。
7. GELU / SiLU：平滑，常用于现代网络和 Transformer。
8. 二分类输出层常用 Sigmoid；多分类输出层常用 Softmax；回归输出层常不加激活。
9. CrossEntropyLoss 前不要手动 Softmax；BCEWithLogitsLoss 前不要手动 Sigmoid。
10. 面试回答主线：定义 → 作用 → 分类 → 典型函数 → 选择原则 → 高频问题。



