# Video-to-Physics-Code TTT

研究资料与 PCVE 气垫球机制验证。项目探索在实时视频驱动的物理代码修订中，如何复用测试时训练样本。

- [新版研究方案](physics-coding.md)
- [验证协议与复现说明](pcve-check/README.md)
- [机制验证源码](pcve-check/check.py)
- [实测结果](pcve-check/results.json)
- [官方轨迹独立核对结果](pcve-check/audit.json)
- [此前世界编码方案](world-coding-proposal.md)
- [Delegated TTT 评估](delegated-ttt-assessment.md)

当前结果是单场景机制诊断，未进行完整训练。原始代码和基准数据来自 PCVE-RigidBench，来源和许可见验证说明。PyBullet 本地二进制不包含在仓库中，需按验证说明安装相应版本。官方发布轨迹与本地重放存在差异，详见研究方案。
