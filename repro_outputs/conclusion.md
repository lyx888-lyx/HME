这个诊断结果非常关键。现在基本可以确定：HME 论文指标难复现，不只是 checkpoint selection 问题，还叠加了 evaluation mask 随机性问题。

也就是说，前面 max_test 接近论文，不能简单理解为“某个 checkpoint 很好”，还可能是：

某个 checkpoint 本身不错
+
那一轮 test mask 抽得比较容易
+
valid/test shuffle=True 导致 mask 不稳定绑定样本

所以现在结论要更新。

1. 现在可以明确判断什么？

你已经查到：

train_epoch 每个 epoch 重新采样 train mask
eval_epoch 每次 valid loss evaluation 重新采样 dev mask
test_epoch 每次 test evaluation 重新采样 test mask
valid/test dataloader shuffle=True

这说明 HME 当前代码的评估不是固定测试集协议，而是：

同一个模型，每次测试时看到的缺失模式都可能不一样。

这会导致两个问题。

第一，checkpoint selection 不稳定。因为 valid loss / valid acc 每次评估都基于新 mask，选出来的 best checkpoint 可能有随机性。

第二，test 指标不稳定。同一个 checkpoint 连续 test，ACC 可以波动 3～4 个点，这已经足以解释为什么某些 epoch 的 max_test 能接近论文。

所以现在不能再把 max_test ≈ paper 理解为“模型严格复现到了论文指标”，而应该理解为：

在动态随机 test mask 下，某些评估抽样可以达到论文表格附近，但这不是稳定、严格的复现结果。

2. 这个发现对你后续做创新非常重要

如果你直接在原始动态 mask 协议下做创新，很容易出现这种情况：

Ours 某一轮 test 抽得好，看起来超过 HME
但换一次 eval mask 或换 seed，又掉下来

这样结果不稳，也容易被质疑。

所以后续要想真正超过 HME，不能只追一次最高值。你应该定一个更严格的标准：

在固定 eval mask 或多次 eval 平均的协议下，Ours 稳定超过 HME reproduced baseline，并尽量超过 HME official table。

这比单次 test 更有说服力。

3. 现在最合理的实验协议应该改成这样

我建议你后续正式实验采用两个评估口径。

口径 A：Author-compatible dynamic eval

这个用于和作者代码保持一致。

train mask 动态采样
valid mask 动态采样
test mask 动态采样
每个 epoch test 一次

但是必须多 seed，并且不能只报 max_test。可以报：

valid-based checkpoint test result
+
repeated test mean±std
口径 B：Controlled fixed eval mask

这个用于你自己的主实验，更严格。

train mask 动态采样
valid/test dataloader shuffle=False
valid/test mask 按 sample_id 固定
每个 MR、每个 seed 固定一份 eval mask

这样所有模型都在完全相同的缺失样本上比较。

我建议你的论文主表用 口径 B，附表或补充实验里放 口径 A，说明你考虑了作者协议。

4. 对“必须超过论文指标”的重新理解

你最终目标是超过 HME official table，这个目标仍然可以保留，但要分层。

第一层：必须超过 Strict HME baseline

也就是在固定协议下，HME 和 Ours 都重新跑。你的方法必须稳定超过 HME。

这是最低要求。

第二层：尽量超过 HME official table

HME official table 可能受动态 eval mask 和 checkpoint selection 影响，所以它可以作为“强参考上界”，但不能作为唯一公平基准。

你最后最好做到：

Ours strict fixed-mask result ≥ HME official result

如果能做到，那说服力非常强。

如果暂时没完全超过 official，但显著超过 strict HME，并且在 dynamic author-compatible 协议下也超过 HME official，那也有写作空间。

5. 现在创新计划要调整

前面我提的创新方向仍然成立，但现在优先级要稍微改一下。

第一优先级：稳定评估协议 + Metric-aligned training

现在已经确定 HME 的一个大问题是：训练目标、checkpoint 选择、评估 mask 都不稳定。

所以第一个创新版本应该做：

HME-MT-Stable
= HME
+ metric-aligned multi-task head
+ valid/test fixed mask protocol
+ repeated-eval mean reporting

先不要急着大改 memory bank。
先解决“模型能不能在严格协议下稳定提高 ACC/F1”。

第二优先级：Reliability-aware missing prompt

因为 mask 是动态的，模型更需要明确知道当前样本缺什么。加：

missing-pattern embedding
MR bucket embedding
available-modality prompt

这个模块成本低，而且和现在诊断结果强相关。

第三优先级：Global memory retrieval

HME 原本 batch 内 cross-sample enhancement 会受 batch shuffle 和 batch composition 影响。你现在发现 valid/test shuffle=True 又进一步增加不稳定性。

所以全局 memory bank 的动机更强了：

用固定训练集 memory 替代随机 batch 内检索，减少增强信息来源的不稳定性。

这会是你论文里的核心创新之一。

第四优先级：Reliability-aware router / MoE

这个用来解决不同缺失模式下“该信谁”的问题。

尤其 MR=0.2 下，HME 下降明显，router 有机会提升。

第五优先级：Teacher-student KD

如果前面三步还不能超过 official HME，就上 KD 冲指标。

6. 现在最建议你做的下一步

我建议不要马上开始大改模型，而是先做一个 controlled fixed eval mask patch。这不是为了复现论文，而是为了给后续创新建立公平基准。

需要做到：

1. valid/test dataloader shuffle=False
2. 每个 sample_id 绑定固定 mask
3. train 仍然动态 mask
4. HME baseline 和 Ours 都用同一套 eval mask
5. 每个 MR、seed 保存 mask 文件

这样你后续的提升才可信。

然后开始做 Version 1：

HME + multi-task metric-aligned head

先看能不能把 fixed-mask strict baseline 提升 1～2 个点。

7. 当前阶段的结论可以这样写

你可以把复现阶段总结成：

通过对 HME 代码的诊断发现，原始实现中训练、验证和测试阶段的 missing mask 均为动态生成，且 valid/test dataloader 使用 shuffle=True，导致同一模型在重复测试时出现明显指标波动。MR=0.1 和 MR=0.2 下，同一模型状态的 test ACC 最大波动范围分别达到约 3.05 和 4.12 个百分点。因此，论文表格附近的 max-test 结果可能同时受到 checkpoint selection 和随机 evaluation mask 的影响。为保证后续创新实验的公平性，本文后续采用固定 eval mask 或 repeated-evaluation mean 的方式重新建立 reproduced HME baseline。

这个结论很有价值，后面可以放进实验设置或复现实验分析里。

8. 我的建议总结

现在你的路线应该是：

复现诊断阶段：可以收尾
↓
建立 controlled fixed-mask baseline
↓
做 HME-MT：multi-task metric-aligned head
↓
加 missing-pattern prompt
↓
加 global memory retrieval
↓
加 reliability-aware router
↓
如果还不够，再加 teacher-student KD

不要再无限追原始 HME 的动态 max-test 指标。你现在已经证明原始评估协议本身不稳定。接下来要做的是：在更严格协议下做出稳定提升，同时尽量超过 HME official table。