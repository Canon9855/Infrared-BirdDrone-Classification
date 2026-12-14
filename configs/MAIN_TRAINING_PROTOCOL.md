# 冻结主训练协议

P8 E1/E4：两域合并训练 4,678 窗、开发 2,661 窗；S0 pooled class-balanced epoch plans；种子 42、3407、2027；AdamW：预训练 encoder 1e−4，新分类头 1e−3，weight decay 1e−4；batch 16（继承 S0），最多 20 epoch，最少 4、patience 4，选择最早的最高两域等权 Development macro-F1 checkpoint。Checkpoint 42 是历史冻结路径，其余两种子为 E1；六个权重重新哈希核对，未反序列化。验证时冻结二分类 argmax，不搜阈值，不靠测试选模型。主模型的输入为 16×1×64×64，经灰度复制与 ImageNet mean/std，ResNet18 和 ShuffleNetV2-x1.0 的共享特征为 512/1024 维。主统计以组等权、域等权，非窗口微平均。关于与 42 历史可能不同的配方，正式附录按 checkpoint 自带训练记录逐项标注，不从 E1 配置倒填。
