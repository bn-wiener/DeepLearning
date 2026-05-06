# 优化器横向对比

> 对比对象：SGD、Momentum、AdaGrad、RMSprop、Adam、AdamW。

## 一、核心特性对比

记号说明：$\theta_t$ 表示第 $t$ 步参数，$g_t=\nabla_\theta L(\theta_t)$ 表示当前梯度，$\eta$ 表示学习率，$\epsilon$ 是防止除零的小常数。$\odot$、平方、开方、除法都表示逐元素运算。下面重点展开递推公式中的缩写项。

| 优化器 | 核心思想 | <div style="min-width: 250px;">基本公式</div> | 展开形式 | 是否使用动量 | 是否自适应学习率 | 主要解决的问题 | 典型优点 | 典型缺点 |
|---|---|---|---|---:|---:|---|---|---|
| SGD | 沿 mini-batch 梯度的反方向更新参数 | $\theta_{t+1}=\theta_t-\eta g_t$ | $\theta_{t+1}=\theta_0-\eta\sum_{k=0}^{t}g_k$<br>逐坐标：$\theta_{t+1,j}=\theta_{0,j}-\eta\sum_{k=0}^{t}g_{k,j}$ | 否 | 否 | 用随机小批量近似整体梯度，降低计算成本 | 实现简单、泛化能力常较好、行为可解释 | 收敛慢；对学习率敏感；在峡谷地形中震荡明显 |
| Momentum | 对历史梯度做指数滑动平均，形成更新惯性 | $v_t=\beta v_{t-1}+g_t$<br>$\theta_{t+1}=\theta_t-\eta v_t$ | $v_t=\beta^t v_0+\beta^{t-1}g_1+\beta^{t-2}g_2+\cdots+\beta g_{t-1}+g_t$<br>若 $v_0=0$：$v_t=\sum_{k=1}^{t}\beta^{t-k}g_k$<br>代入更新：$\theta_{t+1}=\theta_t-\eta\sum_{k=1}^{t}\beta^{t-k}g_k$<br>从初始参数展开：$\theta_{t+1}=\theta_0-\eta\sum_{i=1}^{t}\sum_{k=1}^{i}\beta^{i-k}g_k$ | 是 | 否 | 减少 SGD 震荡，加速一致方向上的更新 | 收敛更快；在狭长损失曲面中更稳定 | 仍需要手动设置全局学习率；动量过大可能越过最优点 |
| AdaGrad | 为每个参数累计历史梯度平方，并按累计量缩放学习率 | $G_t=G_{t-1}+g_t\odot g_t$<br>$\theta_{t+1}=\theta_t-\frac{\eta}{\sqrt{G_t}+\epsilon}\odot g_t$ | $G_t=G_0+\sum_{k=1}^{t}g_k\odot g_k$<br>若 $G_0=0$：$G_t=g_1\odot g_1+g_2\odot g_2+\cdots+g_t\odot g_t$<br>代入更新：$\theta_{t+1}=\theta_t-\frac{\eta}{\sqrt{\sum_{k=1}^{t}g_k\odot g_k}+\epsilon}\odot g_t$<br>逐坐标：$\theta_{t+1,j}=\theta_{t,j}-\frac{\eta}{\sqrt{\sum_{k=1}^{t}g_{k,j}^2}+\epsilon}g_{t,j}$ | 否 | 是 | 让稀疏特征或低频参数获得更大的有效学习率 | 适合稀疏特征；参数级学习率自动调整 | 累计梯度平方只增不减，后期学习率可能过早衰减 |
| RMSprop | 用梯度平方的指数滑动平均替代 AdaGrad 的无限累计 | $s_t=\rho s_{t-1}+(1-\rho)(g_t\odot g_t)$<br>$\theta_{t+1}=\theta_t-\frac{\eta}{\sqrt{s_t}+\epsilon}\odot g_t$ | $s_t=\rho^t s_0+(1-\rho)\sum_{k=1}^{t}\rho^{t-k}(g_k\odot g_k)$<br>若 $s_0=0$：$s_t=(1-\rho)(\rho^{t-1}g_1^2+\rho^{t-2}g_2^2+\cdots+\rho g_{t-1}^2+g_t^2)$<br>代入更新：$\theta_{t+1}=\theta_t-\frac{\eta}{\sqrt{(1-\rho)\sum_{k=1}^{t}\rho^{t-k}(g_k\odot g_k)}+\epsilon}\odot g_t$<br>逐坐标：$\theta_{t+1,j}=\theta_{t,j}-\frac{\eta}{\sqrt{(1-\rho)\sum_{k=1}^{t}\rho^{t-k}g_{k,j}^2}+\epsilon}g_{t,j}$ | 否 | 是 | 缓解 AdaGrad 后期学习率过小的问题 | 非平稳目标中更稳定；适合深度网络训练 | 仍缺少一阶动量；超参数需要调节 |
| Adam | 同时使用一阶动量和二阶自适应学习率 | $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$<br>$v_t=\beta_2v_{t-1}+(1-\beta_2)(g_t\odot g_t)$<br>$\hat m_t=\frac{m_t}{1-\beta_1^t}$，$\hat v_t=\frac{v_t}{1-\beta_2^t}$<br>$\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$ | $m_t=\beta_1^t m_0+(1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}g_k$<br>若 $m_0=0$：$m_t=(1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}g_k$<br>$v_t=\beta_2^t v_0+(1-\beta_2)\sum_{k=1}^{t}\beta_2^{t-k}(g_k\odot g_k)$<br>若 $v_0=0$：$v_t=(1-\beta_2)\sum_{k=1}^{t}\beta_2^{t-k}(g_k\odot g_k)$<br>$\hat m_t=\frac{(1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}g_k}{1-\beta_1^t}$<br>$\hat v_t=\frac{(1-\beta_2)\sum_{k=1}^{t}\beta_2^{t-k}(g_k\odot g_k)}{1-\beta_2^t}$ | 是 | 是 | 结合 Momentum 的方向加速和 RMSprop 的尺度自适应 | 收敛快；默认参数通常可用；对不同参数尺度较鲁棒 | 有时泛化不如 SGD；传统 L2 正则与自适应缩放耦合 |
| AdamW | 将 Adam 的权重衰减与梯度更新解耦 | $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$<br>$v_t=\beta_2v_{t-1}+(1-\beta_2)(g_t\odot g_t)$<br>$\hat m_t=\frac{m_t}{1-\beta_1^t}$，$\hat v_t=\frac{v_t}{1-\beta_2^t}$<br>$\theta_{t+1}=(1-\eta\lambda)\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$ | $m_t=(1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}g_k$<br>$v_t=(1-\beta_2)\sum_{k=1}^{t}\beta_2^{t-k}(g_k\odot g_k)$<br>$\hat m_t=\frac{(1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}g_k}{1-\beta_1^t}$<br>$\hat v_t=\frac{(1-\beta_2)\sum_{k=1}^{t}\beta_2^{t-k}(g_k\odot g_k)}{1-\beta_2^t}$<br>完全代入：$\theta_{t+1}=(1-\eta\lambda)\theta_t-\eta\frac{\frac{(1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}g_k}{1-\beta_1^t}}{\sqrt{\frac{(1-\beta_2)\sum_{k=1}^{t}\beta_2^{t-k}(g_k\odot g_k)}{1-\beta_2^t}}+\epsilon}$ | 是 | 是 | 修正 Adam 中 weight decay 与自适应学习率耦合的问题 | Transformer、LLM、ViT 等模型中非常常用；正则化更清晰 | 仍需调 learning rate、weight decay、scheduler |

## 二、适用场景对比

| 场景 | 更推荐的优化器 | 原因 |
|---|---|---|
| 基础线性模型、凸优化问题 | SGD / Momentum | 简单稳定，便于分析收敛行为 |
| CNN 图像分类训练 | SGD + Momentum / AdamW | 传统 CNN 常用 SGD + Momentum 获得较好泛化；AdamW 也常用于现代训练流程 |
| Transformer、BERT、ViT、LLM | AdamW | 解耦权重衰减，更适合大规模深度模型和自适应训练 |
| 稀疏特征任务，例如词袋、推荐、CTR | AdaGrad / AdamW | AdaGrad 对低频特征友好；现代深度推荐中 AdamW 也常用 |
| 非平稳目标或 RNN 早期实践 | RMSprop / Adam | RMSprop 能避免 AdaGrad 学习率持续衰减；Adam 通常更方便 |
| 追求训练速度和快速验证 | Adam / AdamW | 默认参数可用性较强，冷启动快 |
| 追求最终泛化且训练预算充足 | SGD + Momentum / AdamW | SGD + Momentum 常有强泛化表现；AdamW 在现代架构中表现更稳 |

## 三、调参重点对比

| 优化器 | 最关键超参数 | 常见初始值 | 调参重点 |
|---|---|---|---|
| SGD | learning rate | $0.1, 0.01, 0.001$ | 学习率最关键，通常需要配合学习率衰减 |
| Momentum | learning rate, momentum | momentum 常用 $0.9$ | 先调学习率，再调动量；动量过高可能不稳定 |
| AdaGrad | learning rate, epsilon | learning rate 常比 SGD 稍大 | 注意后期学习率是否衰减过快 |
| RMSprop | learning rate, decay rate, epsilon | decay rate 常用 $0.9$ 或 $0.99$ | 控制二阶矩估计的平滑程度 |
| Adam | learning rate, $\beta_1$, $\beta_2$, epsilon | $\eta=10^{-3}$，$\beta_1=0.9$，$\beta_2=0.999$ | 默认值通常可作为起点，学习率仍最重要 |
| AdamW | learning rate, weight decay, $\beta_1$, $\beta_2$ | $\eta=10^{-4}$ 到 $10^{-3}$；weight decay 常从 $0.01$ 起试 | learning rate 与 weight decay 要分开调，常配合 warmup 和 scheduler |

## 四、优先选择建议

| 目标 | 建议 |
|---|---|
| 想理解优化器原理 | 从 SGD 开始，再看 Momentum、AdaGrad、RMSprop、Adam、AdamW |
| 不确定该用哪个优化器 | 深度学习任务优先从 AdamW 开始 |
| 训练 CNN 且关注泛化 | 试 SGD + Momentum，并配合合适的学习率调度 |
| 训练 Transformer 系列模型 | 优先 AdamW |
| 数据特征高度稀疏 | 可以比较 AdaGrad、Adam、AdamW |
| Adam 训练集效果好但验证集差 | 尝试 AdamW、增加 weight decay、使用学习率衰减，或对比 SGD + Momentum |

## 五、一句话总结

| 优化器 | 一句话记忆 |
|---|---|
| SGD | 最基础的随机梯度下降，简单但依赖学习率 |
| Momentum | 给 SGD 加惯性，减少震荡并加速收敛 |
| AdaGrad | 给每个参数一个随历史梯度自动变小的学习率 |
| RMSprop | 用滑动平均修正 AdaGrad 学习率过早变小的问题 |
| Adam | Momentum + RMSprop，是常用的自适应优化器 |
| AdamW | Adam 的改进版，把权重衰减从梯度更新中解耦出来 |




