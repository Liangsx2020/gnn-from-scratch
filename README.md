<div align="center">

# GNN from Scratch

**Graph Neural Networks, taught the way Feynman would teach.**

*No black boxes. Every line of data flow, written and understood by you.*

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8+-ee4c2c.svg)](https://pytorch.org)
[![PyG](https://img.shields.io/badge/PyG-2.5+-3C2179.svg)](https://pytorch-geometric.readthedocs.io)

</div>

---

## What is this?

A **7-lesson course** that takes you from "what is a graph" to understanding the theoretical upper bound of GNN expressiveness — with zero reliance on framework magic.

**Part 1 (Lessons 1–5):** Build every component from scratch using only **NumPy**. You write the forward pass. You write the backward pass. You write the gradient update. No autograd, no `nn.Module`, no shortcuts.

**Part 2 (Lessons 6–7):** Switch to **PyTorch Geometric (PyG)**. By then you know what every API call does internally — frameworks become productivity tools, not black boxes.

## Why this approach?

Most GNN tutorials start with PyG. You inherit `MessagePassing`, call `forward()`, get 80% accuracy on Cora, and walk away thinking you understand GNNs.

You don't.

This course follows a different philosophy, inspired by Richard Feynman:

> *"You can know the name of that bird in all the languages of the world, but when you're finished, you'll know absolutely nothing whatever about the bird."*

We don't memorize API names. We observe the data flow — shape by shape, number by number — until we truly understand what's happening inside.

## Course Map

### Part 1: From Scratch (NumPy Only)

| # | Topic | What you build | Key insight |
|---|-------|---------------|-------------|
| 01 | **Graph Intuition** | Adjacency matrix, feature matrix, visualization | Graph = Nodes + Edges + Features |
| 02 | **Message Passing** | `A @ X @ W` by hand | Gather → Aggregate → Update |
| 03 | **Trainable GNN** | Full training loop with backprop | Forward → Loss → Backward → Update |
| 04 | **GCN** | Symmetric normalization from scratch | Why degree bias is a problem and how to fix it |
| 05 | **GAT** | Attention mechanism on graphs | Not all neighbors are equally important |

### Part 2: PyG in Action

| # | Topic | What you build | Key insight |
|---|-------|---------------|-------------|
| 06 | **PyG Basics** | GCN on Cora with `GCNConv` | Mapping NumPy → PyG: same logic, better engineering |
| 07 | **GIN & Expressiveness** | Reproduce ICLR 2019 paper on MUTAG | GNN's upper bound = WL test; sum > mean > max |

## What you'll learn

By the end, you will be able to:

- **Hand-write** every step of a GNN (forward, backward, update) in NumPy
- **Explain** why GCN uses symmetric normalization (`D̃^{-1/2} Ã D̃^{-1/2}`)
- **Visualize** what attention scores look like on a real graph
- **Reproduce** a top-tier paper (ICLR 2019 Oral) using PyG
- **Articulate** the theoretical limits of message-passing GNNs (WL test, regular graphs)
- **Choose** the right architecture for a given task — because you understand the tradeoffs, not because the paper says so

## Key Results

| Task | Model | Dataset | Accuracy |
|------|-------|---------|----------|
| Node classification (hand-written) | GNN (NumPy) | Karate Club | 100% |
| Node classification (PyG) | GCN | Cora | ~80% |
| Graph classification (PyG) | GIN | MUTAG | **87.2%** |
| Graph classification (PyG) | GCN | MUTAG | 77.1% |

GIN outperforms GCN by 10% on graph classification — exactly as the theory predicts. You'll see why.

## Quick Start

### 1. Clone

```bash
git clone https://github.com/<your-username>/gnn-from-scratch.git
cd gnn-from-scratch
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** PyTorch Geometric requires PyTorch to be installed first. If you need GPU support, follow the [official PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

### 3. Open and run

Start with `notebooks/01_graph_intuition.ipynb` and work through them in order. Each notebook builds on the previous one.

## Project Structure

```
gnn-from-scratch/
├── notebooks/
│   ├── 01_graph_intuition.ipynb
│   ├── 02_message_passing.ipynb
│   ├── 03_trainable_gnn.ipynb
│   ├── 04_gcn_normalization.ipynb
│   ├── 05_gat_attention.ipynb
│   ├── 06_pyg_basics.ipynb
│   └── 07_gin_powerful.ipynb
├── requirements.txt
├── JOURNEY_AND_OUTLOOK.md    # Full summary + next steps
└── README.md
```

## Philosophy

1. **No black boxes.** If you can't explain it with a concrete example and a hand-calculated number, you don't understand it yet.
2. **From specific to general.** We start with 4-person social networks, not 2708-node citation graphs. Small enough to see every number, real enough to demonstrate every concept.
3. **Know the limits first.** Lesson 7 (GIN paper) teaches you what GNNs *cannot* do — because knowing the boundary is more valuable than knowing the capability.

## Recommended Next Steps

After completing this course:

1. **Heterogeneous GNN** — RGCN, HAN, HGT. Node/edge types provide extra distinguishing signal that helps overcome WL test limitations.
2. **Graph Transformer** — Laplacian PE + global attention. Breaks free from local neighborhood constraints.
3. **Large-scale training** — Neighbor sampling (GraphSAGE-style) for million-node graphs.

## References

- Kipf & Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017
- Veličković et al., *Graph Attention Networks*, ICLR 2018
- Hamilton et al., *Inductive Representation Learning on Large Graphs*, NIPS 2017
- **Xu et al., *How Powerful are Graph Neural Networks?*, ICLR 2019** (Lesson 7)

## License

MIT
