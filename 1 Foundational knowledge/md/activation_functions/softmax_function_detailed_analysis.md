**Softmax 函数详细解析**

定义、公式、图像、数值稳定性、PyTorch 用法与面试高频答案

**文档定位：**这份笔记用于系统理解
Softmax。重点不是只记公式，而是理解它如何把 logits
转换为多分类概率、为什么适合互斥分类任务、为什么训练时常与
CrossEntropyLoss 一起使用。

# 目录

1.  一、Softmax 是什么

2.  二、Softmax 公式与直观计算

3.  三、Softmax 为什么使用指数函数

4.  四、Softmax 的函数图像理解

5.  五、Softmax 适用场景与不适用场景

6.  六、Softmax 与 Sigmoid 的关系

7.  七、Softmax 与交叉熵损失

8.  八、数值稳定性与平移不变性

9.  九、温度参数 Temperature

10. 十、PyTorch / NumPy 使用方式

11. 十一、常见错误

12. 十二、面试高频问题与答案

13. 十三、一页速记总结

# 一、Softmax 是什么

Softmax
是一个把一组实数分数转换为概率分布的函数。模型最后一层通常输出一组原始分数，这组分数叫
logits。

- logits 可以是任意实数，可以为正，也可以为负。

- logits 本身不是概率，因为它们不一定在 0 到 1 之间，也不要求总和为 1。

- Softmax 会把 logits 转换为每个类别的概率，且所有类别概率之和等于 1。

若模型输出 logits 为 z = \[z1, z2, ..., zK\]，Softmax 输出为 p = \[p1,
p2, ..., pK\]，其中每个 pi 都满足 0 \< pi \< 1，并且 Σ pi = 1。

# 二、Softmax 公式与直观计算

Softmax 的公式为：

pi = exp(zi) / Σj exp(zj)

| **符号**   | **含义**                          |
|------------|-----------------------------------|
| zi         | 第 i 个类别的 logit               |
| exp(zi)    | 对 logit 做指数变换，使其变为正数 |
| Σj exp(zj) | 所有类别指数值之和，用于归一化    |
| pi         | 第 i 个类别的预测概率             |
| K          | 类别数量                          |

## 例子：三分类 logits = \[2.0, 1.0, 0.1\]

先计算指数值：exp(2.0)≈7.39，exp(1.0)≈2.72，exp(0.1)≈1.11。总和约为
11.22。

因此：p1≈7.39/11.22≈0.66，p2≈2.72/11.22≈0.24，p3≈1.11/11.22≈0.10。

最终输出概率约为 \[0.66, 0.24, 0.10\]，表示模型更倾向于预测第 1 个类别。

# 三、Softmax 为什么使用指数函数

## 1. 保证输出为正数

概率不能为负数，而 logits 可以是负数。指数函数 exp(x) 永远大于
0，因此可以把任意实数转换为正数。

## 2. 放大较大 logit 的优势

指数函数会放大差距。例如 logits 中 2 和 1 的差距是 1，但
exp(2)≈7.39，exp(1)≈2.72，较大的 logit 会获得明显更高的概率。

## 3. 保持类别排序

如果 z1 \> z2，则 exp(z1) \> exp(z2)，因此 Softmax
不改变类别分数的相对排序，只是把分数归一化为概率。

## 4. 输出总和为 1

因为所有 pi 都除以同一个总和 Σj exp(zj)，所以 Σi pi = Σi exp(zi) / Σj
exp(zj) = 1。

# 四、Softmax 的函数图像理解

Softmax
不是普通的一元函数，它的输入是向量，输出也是向量。因此画图时通常需要固定一部分输入，只让一个变量变化。

## 1. 二分类情况：softmax(\[x, 0\])

当输入为 \[x, 0\] 时，Softmax 输出两个概率。x 越大，第一个类别概率越接近
1；x 越小，第一个类别概率越接近 0。

<img src="../../asserts/activation_functions/softmax_summary/media/image1.png"
style="width:5.8in;height:3.50991in" />

*图 1：二分类 softmax(\[x, 0\]) 的两条互补概率曲线*

当 x=0 时，两个类别 logit 相同，所以两个概率都是 0.5。

## 2. 三分类情况：softmax(\[x, 0, -x\])

三分类情况下，三个类别概率会彼此竞争。某个类别 logit
上升时，它的概率上升，其他类别概率被压低。

<img src="../../asserts/activation_functions/softmax_summary/media/image2.png"
style="width:5.8in;height:3.50991in" />

*图 2：三分类 softmax(\[x, 0, -x\]) 的概率曲线*

# 五、Softmax 适用场景与不适用场景

## 1. 适合多分类任务

Softmax 适合类别互斥的多分类任务，也就是一个样本只能属于一个类别。

| **任务**     | **示例**           | **为什么适合 Softmax** |
|--------------|--------------------|------------------------|
| 手写数字识别 | 0 到 9             | 一张图片只能是一个数字 |
| 图像分类     | 猫 / 狗 / 车       | 类别互斥               |
| 新闻分类     | 体育 / 财经 / 娱乐 | 通常只选一个主类别     |
| 情感分类     | 正向 / 中性 / 负向 | 单一样本输出一个类别   |

## 2. 不适合多标签分类

多标签任务中，一个样本可以同时属于多个类别，例如一张图里同时有“猫、沙发、室内”。这时不能用
Softmax，因为 Softmax 会强制所有标签概率之和为 1。

多标签分类应该使用多个独立 Sigmoid，并配合 BCEWithLogitsLoss。

# 六、Softmax 与 Sigmoid 的关系

| **对比项** | **Sigmoid**                 | **Softmax**            |
|------------|-----------------------------|------------------------|
| 输入       | 一个 logit 或多个独立 logit | 一组 logits            |
| 输出       | 每个值独立映射到 0 到 1     | 输出概率分布，总和为 1 |
| 类别关系   | 类别之间可不互斥            | 类别之间互斥           |
| 常用任务   | 二分类、多标签分类          | 多分类                 |
| 常用 loss  | BCE / BCEWithLogitsLoss     | CrossEntropyLoss       |

## 二分类 Softmax 可以退化为 Sigmoid

当 Softmax 输入为 \[x, 0\] 时，第一个类别概率为：

p1 = exp(x) / (exp(x) + exp(0)) = exp(x) / (exp(x) + 1) = 1 / (1 +
exp(-x))

这正好就是 Sigmoid 函数。因此，二分类任务中常用一个 logit +
Sigmoid，而不是两个 logits + Softmax。

# 七、Softmax 与交叉熵损失

Softmax 通常与交叉熵损失一起使用。多分类交叉熵为：

L = - Σi yi log(pi)

如果真实类别是第 k 类，one-hot 标签中只有 yk=1，其他类别为
0，则交叉熵简化为：

L = - log(pk)

也就是说，交叉熵主要关注模型给真实类别分配了多大的概率。真实类别概率越高，loss
越小；真实类别概率越低，loss 越大。

## PyTorch 中 CrossEntropyLoss 的关键点

PyTorch 的 nn.CrossEntropyLoss() 内部已经包含 LogSoftmax +
NLLLoss，因此训练时应直接输入 logits，而不是先手动 Softmax。

> import torch
>
> import torch.nn as nn
>
> logits = model(x) \# shape: \[batch_size, num_classes\]
>
> target = torch.tensor(\[0, 2, 1\]) \# shape: \[batch_size\]，类别索引
>
> loss = nn.CrossEntropyLoss()(logits, target)

# 八、数值稳定性与平移不变性

## 1. 数值溢出问题

Softmax 中包含指数函数。如果某个 logit 很大，例如 1000，则 exp(1000)
可能导致数值溢出，得到 inf。

## 2. 稳定实现：减去最大值

实际实现时通常会先减去 logits 中的最大值：

softmax(zi) = exp(zi - m) / Σj exp(zj - m)，其中 m = max(z)

这样做不会改变 Softmax 结果，因为分子和分母都乘以了同一个常数
exp(-m)，会相互抵消。

## 3. 平移不变性

Softmax 满足 softmax(z) = softmax(z + c)，其中 c 是加到所有 logits
上的同一个常数。因此 Softmax 关心的是 logits
之间的相对差距，而不是绝对大小。

> import numpy as np
>
> def softmax(z):
>
> z = np.array(z, dtype=float)
>
> z = z - np.max(z) \# 数值稳定
>
> exp_z = np.exp(z)
>
> return exp_z / np.sum(exp_z)

# 九、温度参数 Temperature

带温度参数的 Softmax 形式为：

pi = exp(zi / T) / Σj exp(zj / T)

温度 T 控制输出分布的尖锐程度。

| **温度 T** | **效果**     | **直观理解**                 |
|------------|--------------|------------------------------|
| T \< 1     | 分布更尖锐   | 模型更自信，最大类别概率更高 |
| T = 1      | 标准 Softmax | 正常输出                     |
| T \> 1     | 分布更平滑   | 类别概率差距被拉小           |

<img src="../../asserts/activation_functions/softmax_summary/media/image3.png"
style="width:5.8in;height:3.43046in" />

*图 3：不同温度 T 对同一组 logits 的 Softmax 输出影响*

温度参数常用于知识蒸馏、文本生成、概率校准和对比学习。

# 十、PyTorch / NumPy 使用方式

## 1. 多分类训练

> import torch
>
> import torch.nn as nn
>
> logits = torch.tensor(\[
>
> \[2.0, 1.0, 0.1\],
>
> \[0.2, 3.0, 1.0\]
>
> \])
>
> target = torch.tensor(\[0, 1\])
>
> criterion = nn.CrossEntropyLoss()
>
> loss = criterion(logits, target)
>
> print(loss)

要求：logits shape 为 \[batch_size, num_classes\]，target shape 为
\[batch_size\]，target 是类别索引，不是 one-hot。

## 2. 推理时查看概率

> probs = torch.softmax(logits, dim=1)
>
> pred = torch.argmax(probs, dim=1)
>
> print(probs)
>
> print(pred)

如果 logits shape 为 \[batch_size, num_classes\]，类别维度是
dim=1，因此要沿 dim=1 做 Softmax。

## 3. NumPy batch 版本实现

> import numpy as np
>
> def softmax_batch(z):
>
> z = np.array(z, dtype=float)
>
> z = z - np.max(z, axis=1, keepdims=True)
>
> exp_z = np.exp(z)
>
> return exp_z / np.sum(exp_z, axis=1, keepdims=True)
>
> logits = np.array(\[
>
> \[2.0, 1.0, 0.1\],
>
> \[0.2, 3.0, 1.0\]
>
> \])
>
> probs = softmax_batch(logits)
>
> print(probs)
>
> print(probs.sum(axis=1))

# 十一、Softmax 常见错误

| **错误**                        | **错误写法/现象**                          | **正确做法**                               |
|---------------------------------|--------------------------------------------|--------------------------------------------|
| CrossEntropyLoss 前手动 Softmax | probs = softmax(logits); CE(probs, target) | 直接 CE(logits, target)                    |
| target 使用 one-hot             | target shape 为 \[batch, num_classes\]     | 默认使用类别索引 \[batch\]                 |
| dim 写错                        | softmax(logits, dim=0)                     | 若 shape 是 \[batch, classes\]，使用 dim=1 |
| 多标签任务误用 Softmax          | 标签不互斥却强制总和为 1                   | 使用多个 Sigmoid + BCEWithLogitsLoss       |
| 把概率当作 logits 输入 loss     | 概率已经归一化                             | 训练 loss 通常输入 logits                  |

# 十二、面试高频问题与答案

## 1. Softmax 是什么？

Softmax 是把一组 logits 转换为概率分布的函数。它先对每个 logit
做指数变换，再除以所有指数值之和，使每个输出在 0 到 1 之间，并且总和为
1，常用于多分类任务。

## 2. Softmax 为什么适合多分类？

因为多分类任务中类别互斥，一个样本只能属于一个类别。Softmax
会让所有类别概率之和为 1，表达类别之间的竞争关系。

## 3. Softmax 和 Sigmoid 有什么区别？

Sigmoid 对每个 logit 独立映射到 0 到 1，适合二分类或多标签分类；Softmax
对一组 logits 统一归一化，输出总和为 1，适合互斥多分类。

## 4. 二分类 Softmax 和 Sigmoid 有什么关系？

当 Softmax 输入为 \[x,0\] 时，第一个类别概率等于
exp(x)/(exp(x)+1)=1/(1+exp(-x))，这正是 Sigmoid。

## 5. CrossEntropyLoss 前为什么不加 Softmax？

因为 PyTorch 的 CrossEntropyLoss 内部包含 LogSoftmax 和
NLLLoss，直接输入 logits 更数值稳定。手动先 Softmax
会重复计算，并可能降低稳定性。

## 6. Softmax 如何避免数值溢出？

实际实现中通常先从 logits 中减去最大值，再计算指数。由于 Softmax
对整体平移不变，这样不会改变结果，但可以避免 exp 输入过大导致溢出。

## 7. Softmax 的温度参数有什么作用？

温度 T 控制概率分布的平滑程度。T 小于 1 时输出更尖锐，T 大于 1
时输出更平滑。它常用于知识蒸馏、文本生成、概率校准等场景。

## 8. Softmax 为什么不适合多标签分类？

多标签分类中多个标签可以同时为真，而 Softmax 会强制所有标签概率之和为
1，表达的是互斥竞争关系，因此不适合多标签任务。多标签任务应使用多个
Sigmoid。

## 9. Softmax 输出能不能直接代表模型置信度？

Softmax
输出可作为概率解释，但不一定等于真实置信度。深度模型可能过度自信，因此在高风险场景中还需要概率校准、验证集评估或不确定性估计。

## 10. Softmax 关心 logits 的绝对大小还是相对差距？

Softmax 关心相对差距。对所有 logits 同时加同一个常数，Softmax 输出不变。

# 十三、一页速记总结

- Softmax 输入 logits，输出概率分布。

- Softmax 输出每个值在 0 到 1 之间，且所有值总和为 1。

- Softmax 适合类别互斥的多分类任务。

- Softmax 会通过指数函数放大较大 logit 的优势。

- 二分类 Softmax 可以退化为 Sigmoid。

- 多标签分类不要用 Softmax，要用多个 Sigmoid。

- CrossEntropyLoss 训练时直接输入 logits，不要手动 Softmax。

- Softmax 的稳定实现是先减去 max(logits)，再计算指数。

- 温度 T 小，分布更尖锐；温度 T 大，分布更平滑。

- Softmax 主要看 logits 之间的相对差距，而不是绝对大小。

**一句话总结：Softmax 是多分类任务中把模型原始分数 logits
转换为概率分布的函数，它通过指数放大类别差异，并通过归一化让所有类别概率之和为
1。**



