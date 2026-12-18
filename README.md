# Video-to-Physics-Code TTT

我们研究模型一边观察和执行物理程序，一边从执行反馈中学习，能否在同一次解码结束前改变尚未提交的物理代码。

## Skydive × TTT 的单次生成实验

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
