# 激活函数横向对比

> 对比对象：Sigmoid、Tanh、ReLU、Leaky ReLU、PReLU、ELU、SELU、GELU、Swish/SiLU、Softplus、Softmax。

## 一、核心特性对比

记号说明：输入为 $x$，输出为 $f(x)$。对向量输入 $\mathbf{x}=(x_1,x_2,\dots,x_n)$，第 $i$ 个分量为 $x_i$。下面重点把常见缩写公式展开为分段形式、等价形式或导数形式。

| 激活函数 | 图像 | 核心思想 | 基本公式 | 展开形式 | 输出范围 | 是否零中心 | 主要优点 | 主要缺点 | 常见使用场景 |
|---|---|---|---|---|---|---:|---|---|---|
| Sigmoid | <img src="../../asserts/activation_functions/activation_function_comparison_assets/sigmoid.svg" width="500"> | 将任意实数压缩到 $(0,1)$，常用于概率建模 | $\sigma(x)=\frac{1}{1+e^{-x}}$ | 等价形式：$\sigma(x)=\frac{e^x}{1+e^x}$<br>导数：$\sigma'(x)=\sigma(x)(1-\sigma(x))$<br>完全展开：$\sigma'(x)=\frac{e^{-x}}{(1+e^{-x})^2}$<br>极限：$\lim_{x\to+\infty}\sigma(x)=1$，$\lim_{x\to-\infty}\sigma(x)=0$ | $(0,1)$ | 否 | 输出可解释为概率；平滑可导 | 容易梯度消失；输出非零中心；指数计算较贵 | 二分类输出层、门控结构 |
| Tanh | <img src="../../asserts/activation_functions/activation_function_comparison_assets/tanh.svg" width="500"> | 将输入压缩到 $(-1,1)$，是零中心版 Sigmoid | $\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}$ | 与 Sigmoid 关系：$\tanh(x)=2\sigma(2x)-1$<br>导数：$\tanh'(x)=1-\tanh^2(x)$<br>完全展开：$\tanh'(x)=\frac{4}{(e^x+e^{-x})^2}$<br>极限：$\lim_{x\to+\infty}\tanh(x)=1$，$\lim_{x\to-\infty}\tanh(x)=-1$ | $(-1,1)$ | 是 | 零中心；比 Sigmoid 更适合隐藏层 | 大输入时仍会饱和，存在梯度消失 | RNN 传统隐藏状态、浅层网络 |
| ReLU | <img src="../../asserts/activation_functions/activation_function_comparison_assets/relu.svg" width="500"> | 保留正值，截断负值 | $\operatorname{ReLU}(x)=\max(0,x)$ | 分段形式：$\operatorname{ReLU}(x)=\begin{cases}x,&x>0\\0,&x\le 0\end{cases}$<br>导数：$\operatorname{ReLU}'(x)=\begin{cases}1,&x>0\\0,&x<0\end{cases}$<br>$x=0$ 处不可导，工程中通常取 $0$ 或 $1$ | $[0,+\infty)$ | 否 | 计算简单；缓解正区间梯度消失；稀疏激活 | 负区间梯度为 0，可能出现 dying ReLU | CNN、MLP 隐藏层 |
| Leaky ReLU | <img src="../../asserts/activation_functions/activation_function_comparison_assets/leaky_relu.svg" width="500"> | 给负区间保留一个小斜率 | $\operatorname{LeakyReLU}(x)=\max(\alpha x,x)$ | 分段形式：$\operatorname{LeakyReLU}(x)=\begin{cases}x,&x>0\\\alpha x,&x\le 0\end{cases}$<br>导数：$\operatorname{LeakyReLU}'(x)=\begin{cases}1,&x>0\\\alpha,&x<0\end{cases}$<br>当 $\alpha=0$ 时退化为 ReLU | $(-\infty,+\infty)$ | 近似是 | 缓解 dying ReLU；负区间仍能传播梯度 | $\alpha$ 需要手动指定；负区间表达固定 | CNN、GAN、深层 MLP |
| PReLU | <img src="../../asserts/activation_functions/activation_function_comparison_assets/prelu.svg" width="500"> | 将 Leaky ReLU 的负区间斜率变成可学习参数 | $\operatorname{PReLU}(x)=\max(ax,x)$ | 分段形式：$\operatorname{PReLU}(x)=\begin{cases}x,&x>0\\ax,&x\le 0\end{cases}$<br>对输入导数：$\frac{\partial f}{\partial x}=\begin{cases}1,&x>0\\a,&x<0\end{cases}$<br>对参数导数：$\frac{\partial f}{\partial a}=\begin{cases}0,&x>0\\x,&x\le 0\end{cases}$ | $(-\infty,+\infty)$ | 近似是 | 负区间斜率可学习，表达能力更强 | 增加参数；小数据上可能过拟合 | 深层 CNN、需要学习负半轴行为的网络 |
| ELU | <img src="../../asserts/activation_functions/activation_function_comparison_assets/elu.svg" width="500"> | 负区间用指数函数平滑过渡到负饱和值 | $\operatorname{ELU}(x)=\begin{cases}x,&x>0\\\alpha(e^x-1),&x\le 0\end{cases}$ | 导数：$\operatorname{ELU}'(x)=\begin{cases}1,&x>0\\\alpha e^x,&x\le 0\end{cases}$<br>负区间也可写为：$f'(x)=f(x)+\alpha$，当 $x\le 0$<br>极限：$\lim_{x\to-\infty}\operatorname{ELU}(x)=-\alpha$ | $(-\alpha,+\infty)$ | 近似是 | 负输出有助于均值接近 0；比 ReLU 更平滑 | 指数计算更贵；负区间会饱和 | 深层网络、需要平滑负区间的模型 |
| SELU | <img src="../../asserts/activation_functions/activation_function_comparison_assets/selu.svg" width="500"> | 自归一化激活，配合特定初始化使均值方差趋于稳定 | $\operatorname{SELU}(x)=\lambda\begin{cases}x,&x>0\\\alpha(e^x-1),&x\le 0\end{cases}$ | 展开：$\operatorname{SELU}(x)=\begin{cases}\lambda x,&x>0\\\lambda\alpha(e^x-1),&x\le 0\end{cases}$<br>导数：$\operatorname{SELU}'(x)=\begin{cases}\lambda,&x>0\\\lambda\alpha e^x,&x\le 0\end{cases}$<br>常用常数：$\alpha\approx1.6733$，$\lambda\approx1.0507$ | $(-\lambda\alpha,+\infty)$ | 近似是 | 有自归一化性质；深层前馈网络中稳定 | 对初始化、网络结构、Dropout 形式有要求 | Self-Normalizing Neural Networks |
| GELU | <img src="../../asserts/activation_functions/activation_function_comparison_assets/gelu.svg" width="500"> | 用高斯分布概率对输入进行软门控 | $\operatorname{GELU}(x)=x\Phi(x)$ | 其中 $\Phi(x)=\frac{1}{2}\left[1+\operatorname{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$<br>完全形式：$\operatorname{GELU}(x)=\frac{x}{2}\left[1+\operatorname{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$<br>常用近似：$\operatorname{GELU}(x)\approx0.5x\left(1+\tanh\left[\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right]\right)$<br>导数：$\operatorname{GELU}'(x)=\Phi(x)+x\phi(x)$，其中 $\phi(x)=\frac{1}{\sqrt{2\pi}}e^{-x^2/2}$ | 约 $(-0.17,+\infty)$ | 近似是 | 平滑；小负值不会被硬截断；Transformer 中效果好 | 计算比 ReLU 贵；解释稍复杂 | BERT、GPT、ViT、Transformer |
| Swish / SiLU | <img src="../../asserts/activation_functions/activation_function_comparison_assets/silu.svg" width="500"> | 用 Sigmoid 对输入进行自门控 | $\operatorname{SiLU}(x)=x\sigma(x)$ | 完全展开：$\operatorname{SiLU}(x)=\frac{x}{1+e^{-x}}$<br>带参数 Swish：$\operatorname{Swish}(x)=x\sigma(\beta x)=\frac{x}{1+e^{-\beta x}}$<br>导数：$\operatorname{SiLU}'(x)=\sigma(x)+x\sigma(x)(1-\sigma(x))$<br>等价写法：$\operatorname{SiLU}'(x)=\sigma(x)\left[1+x(1-\sigma(x))\right]$ | 约 $(-0.278,+\infty)$ | 近似是 | 平滑非单调；深层网络中表现稳定 | 指数计算更贵；负区间不完全稀疏 | EfficientNet、部分 CNN/Transformer 变体 |
| Softplus | <img src="../../asserts/activation_functions/activation_function_comparison_assets/softplus.svg" width="500"> | ReLU 的平滑近似 | $\operatorname{Softplus}(x)=\log(1+e^x)$ | 与 ReLU 关系：$\operatorname{Softplus}(x)\approx\max(0,x)$<br>导数：$\operatorname{Softplus}'(x)=\frac{e^x}{1+e^x}=\sigma(x)$<br>极限：当 $x\to+\infty$，$\operatorname{Softplus}(x)\approx x$；当 $x\to-\infty$，$\operatorname{Softplus}(x)\approx0$ | $(0,+\infty)$ | 否 | 平滑可导；可作为正值参数化函数 | 不产生严格稀疏；计算比 ReLU 贵 | 需要正输出的参数化、概率模型 |
| Softmax | <img src="../../asserts/activation_functions/activation_function_comparison_assets/softmax.svg" width="500"> | 将向量映射为概率分布 | $\operatorname{softmax}(\mathbf{x})_i=\frac{e^{x_i}}{\sum_{j=1}^{n}e^{x_j}}$ | 展开：$y_i=\frac{e^{x_i}}{e^{x_1}+e^{x_2}+\cdots+e^{x_n}}$<br>归一化性质：$\sum_{i=1}^{n}y_i=1$，$0<y_i<1$<br>平移不变性：$\operatorname{softmax}(\mathbf{x})=\operatorname{softmax}(\mathbf{x}-c)$<br>数值稳定写法：$y_i=\frac{e^{x_i-\max(\mathbf{x})}}{\sum_{j=1}^{n}e^{x_j-\max(\mathbf{x})}}$<br>Jacobian：$\frac{\partial y_i}{\partial x_j}=y_i(\delta_{ij}-y_j)$ | $(0,1)$ 且总和为 $1$ | 否 | 输出是多分类概率分布；可与交叉熵配合 | 指数计算；大值可能溢出；类别间相互耦合 | 多分类输出层、注意力权重 |

## 二、适用场景对比

| 场景 | 推荐激活函数 | 原因 |
|---|---|---|
| 普通 CNN / MLP 隐藏层 | ReLU / Leaky ReLU | 计算简单，训练稳定，是最常用的默认选择 |
| 担心 dying ReLU | Leaky ReLU / PReLU / ELU | 负区间仍保留梯度 |
| Transformer、BERT、GPT、ViT | GELU / SiLU | 平滑门控特性更适合现代深层架构 |
| 二分类输出层 | Sigmoid | 输出范围为 $(0,1)$，可解释为正类概率 |
| 多分类单标签输出层 | Softmax | 输出各类别概率，且概率和为 1 |
| RNN 传统隐藏状态 | Tanh | 零中心且输出范围有限 |
| 需要正数输出 | Softplus | 平滑且输出严格为正 |
| 自归一化前馈网络 | SELU | 配合 LeCun 初始化和 AlphaDropout 可保持激活分布稳定 |

## 三、梯度与饱和性对比

| 激活函数 | 是否饱和 | 梯度特点 | 对训练的影响 |
|---|---|---|---|
| Sigmoid | 正负两端都饱和 | 远离 0 时梯度接近 0 | 深层网络中容易梯度消失 |
| Tanh | 正负两端都饱和 | 远离 0 时梯度接近 0 | 比 Sigmoid 好，但仍会梯度消失 |
| ReLU | 负区间饱和 | 正区间梯度为 1，负区间梯度为 0 | 训练快，但可能出现死亡神经元 |
| Leaky ReLU / PReLU | 基本不完全饱和 | 负区间有小梯度 | 比 ReLU 更不容易完全失活 |
| ELU / SELU | 负区间饱和 | 负区间梯度逐渐变小 | 激活均值更接近 0，但负区间仍可能梯度小 |
| GELU / SiLU | 软饱和或近似饱和 | 平滑连续，小负值仍有梯度 | 深层模型中通常比硬截断更稳定 |
| Softplus | 负区间趋近饱和 | 导数是 Sigmoid | 平滑但负大值梯度小 |
| Softmax | 相对概率饱和 | 高置信类别会抑制其他类别梯度 | 适合输出层，不适合普通隐藏层 |

## 四、优先选择建议

| 目标 | 建议 |
|---|---|
| 不确定隐藏层用什么 | 先用 ReLU 或 Leaky ReLU |
| 训练 Transformer 类模型 | 优先 GELU，也可以比较 SiLU |
| 二分类预测概率 | 输出层用 Sigmoid |
| 多分类预测概率 | 输出层用 Softmax |
| 负区间不希望完全断梯度 | 用 Leaky ReLU、PReLU、ELU 或 SiLU |
| 需要严格正值参数 | 用 Softplus |
| 想让激活均值更接近 0 | 考虑 Tanh、ELU、SELU、GELU 或 SiLU |

## 五、一句话总结

| 激活函数 | 一句话记忆 |
|---|---|
| Sigmoid | 把实数压到 $(0,1)$，适合二分类概率输出 |
| Tanh | 零中心版 Sigmoid，输出在 $(-1,1)$ |
| ReLU | 正数保留、负数归零，简单高效 |
| Leaky ReLU | 给 ReLU 的负半轴留一条小斜率 |
| PReLU | 让负半轴斜率变成可学习参数 |
| ELU | 负半轴用指数平滑到负饱和值 |
| SELU | 带缩放的 ELU，用于自归一化网络 |
| GELU | 用高斯概率对输入做软门控 |
| Swish / SiLU | 用 Sigmoid 对输入自己做门控 |
| Softplus | ReLU 的平滑版本 |
| Softmax | 把一组 logits 转成概率分布 |


