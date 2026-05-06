我会把深度学习的基本概念总结成一种\*\*“知识树 + 训练流程 + 作用表”\*\*的形式。

单纯按名词罗列很容易散，最好按照模型训练时真实发生的顺序来组织：

\[  
数据 \\rightarrow 模型 \\rightarrow 前向传播 \\rightarrow 损失函数 \\rightarrow 反向传播 \\rightarrow 优化器 \\rightarrow 参数更新 \\rightarrow 评估与泛化  
\]

# 一、按“训练流程”分类

这是最适合初学者理解的一种分类方式。

## 1. 数据相关概念

|                    |                        |
|--------------------|------------------------|
| **概念**           | **作用**               |
| Dataset            | 训练数据集合           |
| Sample             | 单条样本               |
| Feature            | 输入特征               |
| Label              | 监督学习中的真实答案   |
| Batch              | 一次送入模型的一批数据 |
| Batch Size         | 每批样本数量           |
| Epoch              | 模型完整看完一遍训练集 |
| Iteration / Step   | 一次参数更新           |
| Train / Val / Test | 训练集、验证集、测试集 |

这一类概念回答的是：

> 模型从哪里学习？

## 2. 模型结构相关概念

|                     |                                |
|---------------------|--------------------------------|
| **概念**            | **作用**                       |
| Layer               | 网络中的一层计算               |
| Neuron              | 神经元，做加权求和与非线性变换 |
| Weight              | 权重，表示输入的重要程度       |
| Bias                | 偏置，调整输出位置             |
| Activation Function | 激活函数，引入非线性           |
| Hidden Layer        | 隐藏层，提取中间特征           |
| Output Layer        | 输出层，给出预测结果           |

这一类概念回答的是：

> 模型长什么样？

## 3. 前向传播相关概念

|                     |                    |
|---------------------|--------------------|
| **概念**            | **作用**           |
| Forward Propagation | 从输入算到输出     |
| Logits              | 模型输出的原始分数 |
| Softmax             | 把 logits 转成概率 |
| Prediction          | 模型预测结果       |

例如分类任务中：

\[  
x \\rightarrow model(x) \\rightarrow logits \\rightarrow softmax \\rightarrow probability  
\]

这一类概念回答的是：

> 模型如何得到预测？

## 4. 损失函数相关概念

|                     |                        |
|---------------------|------------------------|
| **概念**            | **作用**               |
| Loss Function       | 衡量预测和真实值的差距 |
| MSE                 | 常用于回归任务         |
| Cross Entropy       | 常用于分类和语言模型   |
| Objective Function  | 优化目标               |
| Regularization Loss | 正则项，防止过拟合     |

这一类概念回答的是：

> 模型怎么知道自己错了？

## 5. 梯度与反向传播相关概念

|                     |                      |
|---------------------|----------------------|
| **概念**            | **作用**             |
| Gradient            | 损失函数对参数的导数 |
| Partial Derivative  | 偏导数               |
| Chain Rule          | 链式法则             |
| Backpropagation     | 从后往前计算每层梯度 |
| Computational Graph | 计算图               |
| Autograd            | 自动求导             |
| Gradient Vanishing  | 梯度消失             |
| Gradient Explosion  | 梯度爆炸             |

这一类概念回答的是：

> 模型怎么知道参数该怎么改？

## 6. 优化器相关概念

|               |                        |
|---------------|------------------------|
| **概念**      | **作用**               |
| Learning Rate | 控制每次更新步长       |
| SGD           | 最基础的随机梯度下降   |
| Momentum      | 加入历史方向，减少震荡 |
| RMSProp       | 自适应调整学习率       |
| Adam          | Momentum + RMSProp     |
| AdamW         | Adam + 解耦权重衰减    |
| Weight Decay  | 控制参数大小，提高泛化 |

这一类概念回答的是：

> 模型具体怎么更新参数？

## 7. 训练稳定性相关概念

|                         |                            |
|-------------------------|----------------------------|
| **概念**                | **作用**                   |
| Initialization          | 参数初始化                 |
| Normalization           | 归一化，稳定训练           |
| BatchNorm               | CNN 中常见                 |
| LayerNorm               | Transformer 中常见         |
| Residual Connection     | 残差连接，缓解深层训练困难 |
| Gradient Clipping       | 梯度裁剪，防止梯度爆炸     |
| Learning Rate Scheduler | 学习率调度                 |

这一类概念回答的是：

> 怎么让训练更稳定？

## 8. 泛化与正则化相关概念

|                        |                        |
|------------------------|------------------------|
| **概念**               | **作用**               |
| Overfitting            | 过拟合，训练好测试差   |
| Underfitting           | 欠拟合，训练和测试都差 |
| Dropout                | 随机丢弃神经元         |
| L1 / L2 Regularization | 约束参数复杂度         |
| Data Augmentation      | 数据增强               |
| Early Stopping         | 提前停止训练           |
| Generalization         | 泛化能力               |

这一类概念回答的是：

> 怎么让模型在新数据上也表现好？

# 二、按“模型类型”分类

如果按深度学习模型的发展和应用来分，可以这样写。

## 1. 基础网络

|             |                              |
|-------------|------------------------------|
| **模型**    | **作用**                     |
| Perceptron  | 最简单的人工神经元           |
| MLP         | 多层感知机，处理一般表格特征 |
| AutoEncoder | 学习压缩表示                 |

## 2. 图像模型

|          |                                       |
|----------|---------------------------------------|
| **模型** | **作用**                              |
| CNN      | 提取图像局部特征                      |
| ResNet   | 用残差连接训练很深的 CNN              |
| U-Net    | 图像分割                              |
| ViT      | 把图像切成 patch，用 Transformer 处理 |

## 3. 序列模型

|          |                          |
|----------|--------------------------|
| **模型** | **作用**                 |
| RNN      | 处理序列数据             |
| LSTM     | 改进长期记忆             |
| GRU      | 简化版 LSTM              |
| Seq2Seq  | 序列到序列任务，比如翻译 |

## 4. 注意力与 Transformer

|                      |                             |
|----------------------|-----------------------------|
| **概念**             | **作用**                    |
| Attention            | 动态关注重要信息            |
| Self-Attention       | 序列内部 token 之间互相关注 |
| Multi-Head Attention | 从多个子空间建模关系        |
| Positional Encoding  | 提供位置信息                |
| Transformer          | 现代 NLP 和大模型核心架构   |

## 5. 生成模型

|                      |                          |
|----------------------|--------------------------|
| **模型**             | **作用**                 |
| VAE                  | 基于潜变量生成数据       |
| GAN                  | 生成逼真图像             |
| Diffusion Model      | 高质量图像、视频生成     |
| Autoregressive Model | 自回归生成，比如语言模型 |
| LLM                  | 大语言模型               |

# 三、按“数学基础”分类

这部分适合打基础。

|              |                                |
|--------------|--------------------------------|
| **数学概念** | **在深度学习中的作用**         |
| 向量         | 表示样本、词、特征             |
| 矩阵         | 表示批量计算和线性层           |
| 张量         | 高维数组，深度学习基本数据结构 |
| 导数         | 衡量变化率                     |
| 偏导数       | 多变量函数中某个变量的变化影响 |
| 梯度         | 所有偏导组成的向量             |
| 链式法则     | 反向传播的数学基础             |
| 概率         | 分类输出、生成模型基础         |
| 最大似然     | 很多损失函数的理论来源         |
| 信息熵       | 交叉熵损失的基础               |

# 四、我最推荐的最终总结形式

我会写成这种结构：

深度学习概念体系

1\. 数据层

\- Dataset

\- Sample

\- Feature

\- Label

\- Batch

\- Epoch

2\. 模型层

\- Neuron

\- Weight

\- Bias

\- Layer

\- Activation

\- Architecture

3\. 前向计算层

\- Forward

\- Logits

\- Softmax

\- Prediction

4\. 目标函数层

\- Loss

\- MSE

\- Cross Entropy

\- Regularization

5\. 梯度计算层

\- Derivative

\- Gradient

\- Chain Rule

\- Backpropagation

\- Autograd

6\. 参数更新层

\- Learning Rate

\- SGD

\- Momentum

\- Adam

\- AdamW

\- Scheduler

7\. 训练技巧层

\- Initialization

\- Normalization

\- Dropout

\- Residual

\- Gradient Clipping

8\. 泛化评估层

\- Overfitting

\- Underfitting

\- Validation

\- Test

\- Metrics

9\. 架构演化层

\- MLP

\- CNN

\- RNN

\- LSTM

\- Attention

\- Transformer

\- LLM

# 五、用一句话串起来

最清晰的总结方式是：

> **数据进入模型，模型前向计算得到预测，损失函数衡量错误，反向传播计算梯度，优化器根据学习率更新参数，训练技巧保证稳定，正则化和验证集保证泛化，最终形成不同架构如 CNN、RNN、Transformer。**

也可以压缩成一条主线：

\[  
Data  
\\rightarrow Model  
\\rightarrow Forward  
\\rightarrow Loss  
\\rightarrow Gradient  
\\rightarrow Backprop  
\\rightarrow Optimizer  
\\rightarrow Update  
\\rightarrow Evaluation  
\]

我建议你后面学习深度学习时，就按这个框架往里面填概念。这样不会散。
