<!-- # Loss of Plasticity in Online Permuted MNIST
This repository contains the implementation of the online Permuted MNIST problem.

The first step to replicate the results is to download the data.

```sh
cd lop/permuted_mnist
mkdir data
python3.8 load_mnist.py
```

The next step is to test a learning network that uses backprop to learn.
This command produces 10 temporary cfg files in `temp_cfg`.

```sh
python3.8 multi_param_expr.py -c cfg/bp/std_net.json 
```

Each of the new temporary cfg files can then be used to do one run of backprop.
```sh
python3.8 expr.py -c temp_cfg/0.json 
```

Finally, after completing all the runs, the command below can be used to generate
the plot for the network specified in `cfg/bp/std_net.json`.

```sh
cd plots
python3.8 bp_metrics.py --cfg_file ../cfg/bp/std_net.json --metric accuracy
```

The command above will generate the plot on the left below.
The variance among individual runs is surprisingly small.
Just one run can be used for quick prototyping.

![](plots/mnist_accuracy.png "BP on Online Permuted MNIST")

Similar process can be followed to test other methods like L2 regularization using the config
files specified in `cfg/`.
Some internals like the average weight magnitude of the network can be plotted by changing
the `metric` argument in the command. 
These config files reproduce the results in Figure 6 of the [paper](https://arxiv.org/abs/2306.13812).  -->

# Loss of Plasticity in Online Permuted MNIST 代码重构计划

*（由于原本的代码太混乱了，这里整理新的代码结构，并重构代码的使用方式）*

## 代码结构

*（考虑到以首字母排序会使得阅读逻辑混乱，这里以个人喜好排序=w=，并且无视无关文件）*

### 原仓库

```
lop/
├── permuted_mnist/ （主文件夹）
│   ├── load_mnist.py （下载MNIST数据集）
│   ├── multi_param_expr.py （创建初始参数）
│   ├── online_expr.py （实验主体）
│   ├── cfg/ （参数设置）
│   └── plots/ （可视化图表）
├── nets/ （训练模型，如DeepFFNN、ResNet、Vit等）
│   ├── MyLinear.py （线性模型）
│   └── deep_ffnn.py （适配于图像分类的MLP模型）
├── algos/ （优化算法，如bp、l2、cbp等）
│   ├── bp.py （bp算法、l2算法）
│   └── cbp.py （cbp算法）
└── utils/ （其他工具）
    └── miscellaneous.py （杂项，包括精度、近似秩的计算）
```

### 改后

```
lop
├─permuted_mnist （主文件夹）
│  │  load_mnist.py （下载MNIST数据集）
│  │  load_fashion_mnist.py
│  │  cifar10_data.py
│  │  multi_param_expr.py （创建初始参数）
│  │  online_expr.py （实验主体）
│  │  online_expr_fashion.py （fashion数据集实验主体）
│  │  online_expr_cifar_10.py （cifar_10数据集实验主体）
│  │  plot_plasticity_metrics.py （可视化损失指标）
│  │  plot_compare.py （多实验数据对比）
│  │  visualize_nc3.py （nc3可视化，降维显示最后一层）
│  │  data_preprocess.py （nc值数据处理）
│  │  plot_visualization.py （nc值可视化）
│  │  plot_isotropy_equinormity.py （nc2等角性与等范数性的变化可视化）
│  ├──cfg （参数设置）
│  └──plots （可视化图表）
├──nets （训练模型，如DeepFFNN、ResNet、Vit等）
│     MyLinear.py （线性模型）
│     deep_ffnn.py （适配于图像分类的MLP模型）
├──algos （优化算法，如bp、l2、cbp等）
│     bp.py （bp算法、l2算法）
│     cbp.py （cbp算法）
│     ewc.py （ewc算法）
└──utils （其他工具）
      miscellaneous.py （杂项，包括精度、近似秩的计算）
      neural_collapse.py
```
*（可能会漏）*
### 重置（计划）

1. 将实验过程代码合并简化，并规定什么是实验过程中应当保存的，后续所需的数据可不用重新运行程序获取
2. 提前设定实验参数，通过json文件读取
3. 提前记录任务分配设置，后续保证计算不同训练过程的数据时横轴不变
4. 将杂碎的操作整理到utils
5. 将所有可视化函数塞到plots中（不会大改）

```
lop
├─permuted_mnist （主文件夹）
│  │  load_mnist.py （下载MNIST数据集）
│  │  load_fashion_mnist.py
│  │  cifar10_data.py
│  │  multi_param_expr.py （创建初始参数）（新增实验参数）
│  │  online_expr.py （实验主体）（训练过程转移至trainers）
│  ├──cfg （参数设置）（①新增实验参数）
│  ├──tasks （在使用不同数据集时保存的任务划分，在处理不同数据集时有不同的处理方式）
│  ├──trainers （训练主体函数）
│  │  └──cfg （②训练过程参数设置）（①②二选一）
│  └──plots （可视化图表）
│        plot_plasticity_metrics.py （可视化损失指标）
│        plot_compare.py （多实验数据对比）
│        visualize_nc3.py （nc3可视化，降维显示最后一层）
│        data_preprocess.py （nc值数据处理）
│        plot_visualization.py （nc值可视化）
│        plot_isotropy_equinormity.py （nc2等角性与等范数性的变化可视化）
├──nets （训练模型，如DeepFFNN、ResNet、Vit等）
│     MyLinear.py （线性模型）
│     deep_ffnn.py （适配于图像分类的MLP模型）
├──algos （优化算法，如bp、l2、cbp等）
│     bp.py （bp算法、l2算法）
│     cbp.py （cbp算法）
│     ewc.py （ewc算法）
└──utils （其他工具）
      miscellaneous.py （杂项，包括精度、近似秩的计算）
      neural_collapse.py
```

后续：

1. 整理数据集下载代码
2. 整理可视化代码

## 不同训练过程概要

**原仓库原本的步骤：**

1. 下载数据集（MNIST）

2. 构造初始参数（基于训练模型与优化方法）（容易被忽视）

3. 训练主体（online_expr.py）

训练主体又有以下步骤：

1. 读取参数并初始化训练模型与优化方法

2. 加载并构造数据集（permuted_mnist）
- 值得注意的是，原代码是在每一个任务训练前构造的对应数据集，后续需要单独处理并保存，方便后续数据指标的计算

3. 训练并记录最终结果

**改后**结构几乎不变，但是加了很多东西（比较多且绕）：

1. 新增不同数据集和ewc算法

2. 实现独立训练、持续训练、联合训练

3. 引入nc指标

4. 新增不同可视化函数


## NC值计算相关事项

### 前提

h代表不同分类器最后一层参数，

### 计算公式

#### NC1








