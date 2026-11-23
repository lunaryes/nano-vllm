量化（Quantization）本质上是：用更少的比特表示原本精度更高的数值，以减少模型的存储、内存带宽和计算成本。

但问题是：原本可以表示很多不同数值，现在只能从有限的整数中选择一个。因此，量化需要解决的核心问题是：如何用有限的数值表示尽可能准确地逼近原始权重和激活值。

## 量化具体包括哪些事情？

一个完整的量化方案通常需要考虑下面这些环节。

1\. 确定量化对象

决定哪些数据需要量化。

- Weight（权重）：Linear、Conv 等层中的参数。
- Activation（激活值）：层与层之间传递的中间结果。
- KV Cache：大语言模型推理时保存的 Key、Value。
- 还可能涉及梯度或优化器状态，但这些通常属于训练量化的范畴。

2\. 选择数值格式和位宽

决定用多少位表示一个数，以及用什么数值类型。例如fp32、fp16、fp8、int8、fp4、int4.
浮点数还有不同的表示格式，区别在于指数位数与精度位数的设置。

3\. 确定 scale 和 zero-point

这是量化最核心的步骤之一。

- Scale（缩放因子）：决定整数相邻两个量化级别在原始数值空间中相差多少。
- Zero-point（零点）：决定整数中的哪个数代表原始数值 0。

常见的仿射量化形式为：

$$q=\operatorname{clip}\left( \operatorname{round}\left(\frac{x}{scale}\right)+zero-point \right) $$

$$ \hat x=s(q-z) $$

对称量化通常令 zero-point=0；非对称量化可以使用非零的 zero-point。

4\. 决定 scale 的粒度

即 per-tensor、per-channel、group-wise 等方案。

Per-tensor：1 个 scale，整个张量共用一个 scale，开销小，但容易被离群值影响。

Per-channel：每通道一个，每个输出通道可以有独立 scale，适合通道之间数值范围差异较大的权重。

Group-wise：每组一个，每若干个权重共享一个 scale，例如每 32 或 128 个权重一组，在精度、元数据开销和硬件效率之间折中。

5\. 处理离群值和量化误差

需要决定如何处理极大或极小的数值。

常见方法包括：

- Clipping（截断）：忽略或限制极端值，换取正常值更高的精度。
- 更细的量化粒度：使用 per-channel 或 group-wise scale。
- 校准（Calibration）：用代表性数据确定合适的 scale 和截断范围。
- 权重平滑或重参数化：例如 SmoothQuant，通过变换权重和激活值的数值分布，降低激活离群值带来的困难。
- 量化感知训练（QAT）：训练期间模拟量化误差，让模型适应低精度表示。

6\. 设计实际计算和部署方式

量化后的模型不一定自动变快。还需要考虑：

- 硬件是否支持 INT8、INT4 或 FP8 运算。
- 矩阵乘法是否可以直接使用低精度输入。
- 累加是否使用 INT32 或其他更高精度格式。
- scale 如何应用，以及是否需要反量化。
- 模型格式、算子内核和推理框架是否兼容。

## 量化时，scale 是如何确定的？

这是量化算法之间的重要区别。

### 方法 A：根据最大值确定 scale

优点是能覆盖整个权重范围；缺点是，如果绝大多数权重都集中在 ±0.1，量化步长就会过大。

### 方法 B：截断离群值，再确定 scale

这时正常值可以获得更细的量化网格，但 ±8 的离群值会超出范围，必须被截断或通过其他机制处理。

这两种方法体现了量化的根本权衡：

- 范围覆盖得越广，不一定意味着正常值越精确。
- 网格越细，也不一定意味着整体误差越小。
- 最终目标是降低对模型输出和任务效果的影响，而不仅仅是让单个权重的误差最小。

## 四、模型量化有哪几种主要实施路线？

| 方法                | 核心做法                            | 典型场景                       |
| ------------------- | ----------------------------------- | ------------------------------ |
| PTQ（训练后量化）   | 模型训练完成后再量化                | 希望快速压缩现有模型           |
| QAT（量化感知训练） | 训练中模拟量化误差                  | 对低比特精度要求较高           |
| 动态量化            | 某些 scale 在推理时根据输入动态计算 | 激活范围随输入变化较大的场景   |
| 静态量化            | 通过校准数据预先确定激活量化参数    | 部署时希望减少动态量化开销     |
| 权重量化            | 主要压缩模型参数                    | 大语言模型的存储和内存带宽优化 |
| 权重与激活联合量化  | 同时压缩权重和中间激活              | 进一步降低推理计算和内存成本   |

这些分类不是完全互斥的。例如，一个模型可以同时使用 PTQ、group-wise 权重量化和动态激活量化。


# KVcache fp8 量化
改造目的: 目前并发数受到budget、max_num_seqs、cache容量的限制：
对于prefill阶段：
首先budget=16384 tokens，max_seq_len=4096,16384/4096=4,最少容纳4条。

max_num_seqs=512，远远达不到。

prepare_prefill阶段会一次性申请整条prompt所需的cache空间，所以可以计算：
$$KVcache_{perToken}=2* Byte * layers * kvheads * headdim=2* Byte* 28 * 8 * 128=112kB$$
一个block就是$112kB*256=29MB$
在4.8GB下大约有169块block，即最少容纳$169*256/4096=10条seq$

很显然，影响并发数的主要是budget和kvcache。

所以减小Bytes可能可以达到通过减少kvcache提高并发。

## scale
fp8本身具有稳定的相对精度，一般使用对称量化，非对称量化可能会破坏本来的相对精度。

K和V其本身的特性在一定程度影响了对于scale的粒度的选择。
- K:per-dim。从抽象层次上看，K在每个维度上容纳了各自的特征信息。不同维度可能会带来比较大的权重数值差异。
- V:per-token。V则代表了token要取回的信息，不同 token 可能存在不同的数值尺度。

使用这样的粒度是为了尽可能地减少量化精度的损失。但只是理论上的推测，但实际效果还需要实验统计。



依旧是出于fp8稳定的相对精度，fp8本身就具有良好的对大数值的适应能力，使用截断应对离群值可能会引入额外误差。
> 在实际工程中，如果离群值不重要，使用截断策略可能还是会获得收益.
还有一种好的方法是旋转（Hadamard 一类，QuaRot）。但是会引入额外的开销。（特别是在V上，最重要的原因是它不能折入softmax里，而它是 O(n_q·L²)​——比 attention 本身（O(n_q·L·d)）还贵 L/d 倍。）

所以目前先使用最简单的算法：由极值决定scale。

## 策略
K需要离线量化；V可以在线量化。

首先对于K来说，它是per_dim的，所以对于一批batch它必须等待所以token的rope计算完成再进行动态量化，这样子的读写成本会很高。所以K选择静态缩放的策略。

V则可以选择动态缩放。

## 量化入口
attention.py 的 store_kvcache中。

## 静态量化的步骤
**把“扫一遍所有token算 amax”这件事从推理路径上搬走，放到离线做一次，然后把结果冻结成常量。​ 它仍然要跑 forward，只是不用每步跑。**

### “放到离线做一次”具体指：

1. 准备一批标定 prompt（几百条，覆盖你预期的主要长度和领域）。
2. 加载模型，跑真实 forward。
3. 在模型对k做完rope的地方后挂一个统计分支：对每个 (layer, kv_head, d) 累积 max|k|。这批 prompt 跑完，你得到 [28, 8, 128] 的 amax。
4. 算出 s = (amax·(1+margin)) / 448，s使用fp32的数据格式，存成文件。这一步之后，标定集就可以丢掉。
> fp8主要有E4M3和E5M2两种类型，前者精度高，后者动态范围大。这里使用前者，它的范围是$2^{-6}-448$,基本的式子是$s=amax/448$,不过为了工程上的安全，往往需要将amax往大估算一下。

然后服务启动时，ModelRunner 加载这个文件，把 s 挂成 buffer。此后整个推理路径上不存在任何 max、任何跨 token 归约、任何扫描。

不过在当前模型中，k的计算路径是：
```python
# 来自qwen3Attention
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states) # qkv的计算
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1) # 分离
        # 维度拆分
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if not self.qkv_bias: # RMSnorm归一化
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k) # RoPE
        o = self.attn(q, k, v) # attention计算：将kv缓存到cache再进行计算
        output = self.o_proj(o.flatten(1, -1))
        return output
```
其中关键的就是RMSnorm和RoPE：
首先是RMSnorm，它为k制定了一个天然的上界。
$$
\boxed{
\|k\|_2
\leq
\sqrt{D}\|\gamma\|_\infty
}
$$
对于per-dim，由于D（kvHead维度）是固定的，所以上界的影响因素是每个维度上的$\gamma$.
其次是RoPE，它又通过配对的形式改变了k每个token上各特征的长度分配。所以对于per-dim，需要将该影响因素纳入考虑范围，即不止需要考虑当前dim的$\gamma$，也需要考虑与之配对的dim的$\gamma$。
综上，scale=√128 × max(|γ_d|, |γ_{d+64}|) / 448

最后使用k/scale即可

## 反量化
由公式$q * k = q * k/s * s$可知，只需要将scale乘进q中即可完成反量化

# V的量化
V使用per-token的在线量化。