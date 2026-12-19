# Video-to-Physics-Code TTT

我们研究一段视频如何变成可执行的物理程序。模型在程序写完前操控自己的仿真副本，利用运动反馈在测试时校准视觉到代码的映射。更新后的模型再决定下一次运行什么。

## 当前结果　把快权重写入 VLM 并学习更新方式

在冻结的 Qwen3-VL-2B 最后一层注意力输出投影前加入分头快权重。用 9 道 PhySimCode 开发题训练写入度量，另用 6 道隔离题比较后续物理编码和自主试探。六次实时改口全部撤回了尚未提交的代码。即时读取和延迟读取的主动试探相同，同历史重置也没有改变首答，各组均命中 8/40 个参数，首次新命中为零。共享结构对照修复了两次家族误判。现有结果支持流内读写与撤销，尚无学习改善物理编码的证据。

- [推导、交互窗口与复现](physimcode-check/INTERNAL.md) · [上一轮的物理取证诊断](physimcode-check/PHYSICS_DEBUG.md)
- [写入算子](physimcode-check/physical_write.py) · [注意力层挂载](physimcode-check/internal.py) · [外环训练](physimcode-check/fit_internal.py) · [可打断播放](physimcode-check/live_internal.py)
- [逐题配对](physimcode-check/internal-results/paired.csv) · [逐词分差](physimcode-check/internal-results/decisions.csv) · [非线性误差分解](physimcode-check/internal-results/shifts.csv)

## 前期结果　执行反馈能否改善未完成的程序

在 9 题开发和 30 题验证中，模型用物理副本的执行后果更新内部预测器，再让新到视频帧改变逐词读数。验证集有 17 个未执行且不同轨的第三候选，非线性内模型的收益符号命中 8 个，同键查表命中 11 个。即时读取在 2 题改变了启动的副本，30 份首答均与延迟读取及同历史重置相同，参数命中 18/200。第一阶段未过方向门槛，外环训练未启动。

固定路径复核发现，10 条初稿判错家族的验证题都执行了正确家族的替换副本。原模型给出超过 20 的首词分差，当前单位球读出在固定系数下最多能补回 20。该处的提交规则限制了模型使用已获得的证据。

- [研究问题、完整结果、数学推导与复现](physimcode-check/EXECUTION.md)
- [内模型](physimcode-check/moments.py) · [冻结视觉和代码模型](physimcode-check/execution.py) · [流内读写](physimcode-check/live_execution.py)
- [旧八对](physimcode-check/execution-results/pairs.csv) · [未见分支](physimcode-check/execution-results/val/calibration.csv) · [逐题时序](physimcode-check/execution-results/val/timing.csv) · [验证集首答](physimcode-check/execution-results/val/summary.csv)

## 前期结果　流内物理编码与测试时学习

在固定的 9 条 PhySimCode 视频上，比较两种写入规则。两者都在 2 条上改变了下一批实际试探。加入源片响应约束后，其中一条弹簧视频还出现了从权重到取证、再由取证改变未提交代码的完整路径。但改出的质量值刚刚试过，参数没有多命中。两种规则的闭环首答都命中 6/60 个参数，和同历史重置相同。当前证据支持行为变化，尚未证明能写出更准确的新物理程序。

- [九条配对结果、反例与复现](physimcode-check/GROUNDING.md) · [122 的原始记录](physimcode-check/response-results/122.json)
- [信息流与试探选择](docs/inflight-jacobian-ttt.md) · [多词似然与梯度推导](docs/transfer.md) · [源片响应约束](docs/response-constraint.md)
- [权重更新](physimcode-check/grounding.py) · [事件改向和执行](physimcode-check/causal_blocks.py) · [独立评测](physimcode-check/score_grounding.py)
- [原写入对照表](physimcode-check/grounding-results/summary.csv) · [响应约束对照表](physimcode-check/response-results/summary.csv) · [离线核验](physimcode-check/verify_grounding.py)

## Phase 0　单次解码期间的数字读出

在固定的 9 条 PhySimCode 视频上，冻结 Qwen3-VL-2B-Instruct，将秩一快权重更新接入生成头。即时读取改变了 9/9 条的数字 logits，只有 1/9 条改变实际程序。唯一的变化发生在 BF16 同分时。对相同前缀复算 FP32 输出投影后，两个条件的首位选择在全部 9 条上相同。目前证据支持生成中传递物理反馈，尚未证明稳定的改码收益。

- [实验设计、复现与结论](physimcode-check/INFLIGHT.md)
- [快权重计算](physimcode-check/fast_weight.py) · [逐帧执行与解码](physimcode-check/inflight.py)
- [逐条配对结果](physimcode-check/inflight-results/paired.csv) · [精度复核](physimcode-check/inflight-results/projection.csv) · [独立回放](physimcode-check/verify_inflight.py)

## 早期 PCVE 气垫球与跨版本复用研究

- [跨版本研究方案](physics-coding.md)
- [验证协议与复现说明](pcve-check/README.md)
- [机制验证源码](pcve-check/check.py)
- [实测结果](pcve-check/results.json)
- [官方轨迹独立核对结果](pcve-check/audit.json)
- [此前世界编码方案](world-coding-proposal.md)
- [Delegated TTT 评估](delegated-ttt-assessment.md)

PCVE 部分是单场景机制诊断，未进行完整训练。原始代码和基准数据来自 PCVE-RigidBench，来源和许可见验证说明。PyBullet 本地二进制不包含在仓库中，需按验证说明安装相应版本。官方发布轨迹与本地重放存在差异，详见研究方案。
