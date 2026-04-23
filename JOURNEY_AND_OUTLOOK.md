# GNN Learning Journey: 总结与展望

> "The first principle is that you must not fool yourself — and you are the easiest person to fool."
> — Richard Feynman

---

## 课程回顾

### 第一部分：从零手搓（纯 NumPy，没有任何框架）

从「图是什么」开始，一步步手搓到 GNN 的理论上界。每一行代码都知道为什么存在。

| 课 | Notebook | 核心概念 | 关键产出 |
|---|----------|---------|---------|
| 01 | `01_graph_intuition.ipynb` | 图 = 节点 + 边 + 特征 | 邻接矩阵 A、特征矩阵 X、空手道俱乐部 |
| 02 | `02_message_passing.ipynb` | 消息传递：收集 → 聚合 → 更新 | `A @ X @ W` 的完整 data flow |
| 03 | `03_trainable_gnn.ipynb` | 训练闭环：forward → loss → backward → update | 100% 准确率的手写 GNN（空手道俱乐部） |
| 04 | `04_gcn_normalization.ipynb` | GCN：对称归一化 + 自环 | `D̃^{-1/2} Ã D̃^{-1/2}` 的手动计算和验证 |
| 05 | `05_gat_attention.ipynb` | GAT：可学习的邻居注意力 | α_ij 的计算、训练、可视化 |

### 第二部分：用 PyG 武装（理解框架，不是被框架驾驭）

| 课 | Notebook | 核心概念 | 关键产出 |
|---|----------|---------|---------|
| 06 | `06_pyg_basics.ipynb` | PyG 数据结构 + GCNConv | edge_index 映射、Cora 节点分类 ~80% |
| 07 | `07_gin_powerful.ipynb` | GNN 能力边界：WL test、GIN | MUTAG 图分类：GIN 87% > GCN 77% |

---

## 你掌握的核心知识

### Data Flow（你每一步都手搓过）

```
Input: A (邻接矩阵, N×N) + X (特征矩阵, N×F) + y (标签)

Forward:
  h1 = ReLU(A_norm @ X @ W1 + b1)     ← 消息传递 + 归一化
  logits = h1 @ W2 + b2                ← 分类头
  probs = softmax(logits)              ← 概率分布

Loss:
  L = -Σ y_i * log(p_i)                ← 交叉熵

Backward（链式法则）:
  d_logits = probs - one_hot(y)        ← softmax + CE 合并梯度
  d_W2 = h1.T @ d_logits
  d_W1 = (A @ X).T @ d_h1_pre_relu
  ...                                  ← 逐步回传

Update:
  W -= lr * d_W                        ← 梯度下降
```

### 三种 GNN 架构的本质区别

| 模型 | 邻居权重怎么定 | 核心公式 | 解决什么问题 |
|------|-------------|---------|------------|
| 普通 GNN | 直接求和 | `A @ X @ W` | 最基本的消息传递 |
| GCN | 度归一化 | `D̃^{-1/2} Ã D̃^{-1/2} X W` | 度偏差：公平投票 |
| GAT | 可学习注意力 | `Σ α_ij W h_j` | 邻居重要性不同：加权投票 |
| GIN | sum + MLP | `MLP((1+ε)h_i + Σ h_j)` | 最大表达能力：单射聚合 |

### 聚合函数的表达力层级

| 聚合 | 单射？ | 保留什么 | 丢失什么 |
|------|--------|---------|---------|
| mean | 否 | 平均值 | 数量信息（{1,1,2} 和 {1,2,2} 可能混淆） |
| max | 否 | 最大值 | 频率信息（{1,1,3} 和 {1,3,3} 可能混淆） |
| sum | 是（高维空间） | 什么 + 有多少 | 理论上不丢失 |

---

## GNN 的能力边界

### 你知道的三个层级

**第1层：聚合函数的选择**
- mean < max < sum
- sum 是多重集上最强的聚合方式
- 但一维标量上 sum 也有失败案例（{1,3} vs {2,2}）

**第2层：消息传递框架的上界**
- 任何基于邻居聚合的 GNN，表达能力 ≤ WL test
- GIN（sum + MLP + ε）达到了这个上界
- GIN 就是「可学习的 WL test」

**第3层：WL test 本身的限制**
- WL test 分不开某些正则图（所有节点度相同的对称图）
- 这是「只看邻居」这个范式的根本限制
- 不是 sum/mean/max 的问题，是局部消息传递的局限

### 关键认知

> GNN 不是万能的。知道它不能干什么，比知道它能干什么更重要。

---

## 下一步方向与优先级

### 第一优先：异构图神经网络

**为什么优先？** 你已经明确了这是下一步方向。从理论角度看，异构图的节点/边类型信息正好能弥补 WL test 在同构图上的盲区。

- **RGCN**：最简单的起点。每种边类型一个权重矩阵。概念上就是「对不同关系用不同的 GCN」
- **HAN**（Heterogeneous Attention Network）：引入注意力到异构图。对不同类型的邻居用不同的注意力头
- **HGT**（Heterogeneous Graph Transformer）：Graph Transformer 的异构版本。结合了类型感知的注意力机制

从同构图 GNN 到异构图 GNN，核心变化只有一个：**把「所有邻居一视同仁」变成「不同类型的邻居用不同的变换」。** 你已经掌握了同构图的消息传递，这个延伸是自然的。

### 第二优先：Graph Transformer

**为什么值得学？** 位置编码（Laplacian PE / Random Walk PE）解决的是和 GIN 论文同一个问题——让节点超越局部邻居的限制，获得全局结构信息。

- 即使 WL test 分不开的图，加了位置编码后可能就分得开了
- 这和异构图的思路互补：异构图靠「类型信息」区分，Graph Transformer 靠「全局位置」区分
- 两者可以组合：异构图 + 位置编码

### 第三优先：大规模图训练

这是工程问题，不是概念问题。等你需要处理百万级节点的图时再学。核心概念是 GraphSAGE 的邻居采样——不用全部邻居，随机采样一部分。

### 暂不需要深入的方向

- **图生成**（GraphVAE, GraphGAN）：等有具体的生成任务需求再碰
- **具体应用**（推荐系统、药物发现）：等有项目再学

---

## 学习方法论总结

这次课程验证了一个学习路径的有效性：

1. **先手搓，再用框架** — 你在 NumPy 里看到了每一步 data flow，用 PyG 时不会迷茫
2. **先具体，再抽象** — 每个概念从具体的数字和例子开始，不是先上公式
3. **先知道边界，再探索前沿** — 你先学了 GNN 不能干什么（GIN 论文），这比盲目试新方法高效得多
4. **代码不是让工具写的，是自己组装的** — 你逐个 cell 粘贴、运行、验证，过程中的停顿就是学习

---

## 项目文件索引

```
gnn-learn/
├── notebooks/
│   ├── 01_graph_intuition.ipynb       # 图的基础：A, X, 可视化
│   ├── 02_message_passing.ipynb       # 消息传递：GNN 的核心
│   ├── 03_trainable_gnn.ipynb         # 手写训练循环：forward/backward/update
│   ├── 04_gcn_normalization.ipynb     # GCN：对称归一化
│   ├── 05_gat_attention.ipynb         # GAT：注意力机制
│   ├── 06_pyg_basics.ipynb            # PyG 入门：Cora 节点分类
│   └── 07_gin_powerful.ipynb          # GIN 论文精读：GNN 的能力边界
├── requirements.txt
└── JOURNEY_AND_OUTLOOK.md             # 本文件
```

---

*Generated with Feynman's perspective — 知道边界，才有方向。*
