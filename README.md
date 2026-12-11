# Logistic Regression from Scratch — TDD & PyTest (Session 5, Practice 3)

纯 numpy 手写逻辑回归：sigmoid、二元交叉熵、梯度下降，全部自己实现。

## 目录结构

```
logistic-regression-tdd/
├── logistic_regression.py
├── tests/
│   └── test_logistic_regression.py
├── requirements.txt
└── .github/workflows/test.yml
```

## 数学推导

三步走：线性打分 → sigmoid 压成概率 → 0.5 阈值判类。

$$z = \mathbf{X}\mathbf{w} + b, \qquad p = \sigma(z) = \frac{1}{1+e^{-z}}, \qquad
\hat y = \begin{cases}1 & p > 0.5\\ 0 & p \le 0.5\end{cases}$$

损失用二元交叉熵（BCE / log loss）：

$$L = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i\log p_i + (1-y_i)\log(1-p_i)\Big]$$

关键结论——**sigmoid 的导数会和对数项完美抵消**：

$$\frac{\partial L}{\partial z} = p - y$$

所以权重梯度跟线性回归长得一模一样，**唯一的区别是没有那个 2**：

$$\frac{\partial L}{\partial \mathbf{w}} = \frac{1}{n}\mathbf{X}^\top(\mathbf{p}-\mathbf{y}),
\qquad
\frac{\partial L}{\partial b} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)$$

这就是为什么 sigmoid + BCE 是天生一对：梯度只需要 $p-y$，不用再乘 $\sigma(1-\sigma)$，
数值上更稳。

> **对比记忆**：线性回归（MSE）的梯度带 $\frac{2}{n}$，逻辑回归（BCE）带 $\frac{1}{n}$。
> 两者形式相同，差的就是平方求导掉下来的那个 2。

## 填的空

```python
linear_model = np.dot(X, self.weights) + self.bias
y_predicted  = self._sigmoid(linear_model)
dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
db = (1 / n_samples) * np.sum(y_predicted - y)
self.weights = self.weights - self.lr * dw
self.bias    = self.bias    - self.lr * db

y_predicted_cls = [1 if i > 0.5 else 0 for i in y_predicted]
def _sigmoid(self, z): return 1 / (1 + np.exp(-z))
```

`_sigmoid` 我做了数值稳定处理：`np.clip(z, -500, 500)` 后再算 `exp`。
不 clip 的话，$z = -1000$ 时 `np.exp(1000)` 会溢出成 `inf`，虽然结果仍然是 0，
但会抛 `RuntimeWarning` 并污染日志。

## ⚠️ 关于老师的测试数据（重要）

老师给的测试这样造数据：

```python
X_class0 = np.random.randn(100, 2) + [1, 1]
X_class1 = np.random.randn(100, 2) + [3, 3]
...
assert accuracy > 0.95
```

**这个断言在数学上不可能成立。**

两个簇的中心距离只有 $\sqrt{(3-1)^2+(3-1)^2} = \sqrt{8} = 2.83$，而每个簇的标准差是 1。
对两个等协方差的高斯分布，任何分类器的准确率上限（贝叶斯最优）是：

$$P_{\text{correct}} = \Phi\!\left(\frac{d}{2}\right) = \Phi(1.414) \approx \mathbf{0.9214}$$

也就是说 **最好也只能到 92.14%**，永远到不了 95%。这不是实现的问题，是数据几何决定的。

在本机用 seed=42 复现，最优线性边界（法向量沿中心连线、阈值取在中点）得到 **0.9250**。
而我的实现训出来的准确率恰好也是 **0.9250**——说明它收敛到了全局最优解，不是没训够。

**处理方式**：把簇中心拉开到 `[0,0]` 和 `[4,4]`（距离 5.66，理论上限 0.998），
让 `> 0.95` 这个断言有意义；同时保留一条
`test_original_cluster_geometry_is_not_linearly_separable`，用原始几何跑，
断言 `0.90 <= acc <= 0.95`，把「天花板是 0.92」这件事写进测试里。

这样做的理由：测试要么绿，要么红得有意义。原来的测试是**永远红**，红本身不携带任何信息。

## 实测结果

| 数据集 | 准确率 | BCE 损失 |
|---|---|---|
| 老师原始几何 `[1,1]` vs `[3,3]` | **0.9250**（= 理论上限） | 0.6931 → 0.1597 |
| 拉开后 `[0,0]` vs `[4,4]` | **1.0000** | 0.6931 → 0.0195 |

初始损失 0.6931 就是 $\ln 2$ ——「永远输出 0.5」的瞎猜基线。训练后掉到 0.02 以下。

原始几何下学到的参数：$\mathbf{w} = [1.769, 1.624]$、$b = -6.878$。
两个分量几乎相等，方向沿 $45°$，正是两个簇中心连线的方向（$[2,2]$），符合预期。

## 六个测试

| 测试 | 检查什么 |
|---|---|
| `test_logistic_regression_on_synthetic_data` | 可分数据上准确率 > 0.95 |
| `test_predict_returns_correct_shape` | `predict()` 形状与 `y` 一致 |
| `test_original_cluster_geometry_is_not_linearly_separable` | 原始几何下 acc 落在 [0.90, 0.95]，证明实现达到最优 |
| `test_sigmoid_is_bounded_and_centred` | sigmoid(0)=0.5，值域在 (0,1)，极端值不产生 NaN |
| `test_predict_proba_matches_predict_threshold` | `predict()` 严格等于 `predict_proba() > 0.5` |
| `test_bce_loss_decreases` | 损失下降且低于 ln2 基线 |

## 一个浮点细节

`sigmoid(0) = 0.5` 精确成立，但两端不对称：

- `sigmoid(-500) = 7.1e-218`（一个极小的正数，`exp(500)` 约 1.4e217，还没溢出）
- `sigmoid(+500)` 被舍入成 **精确的 1.0**，因为 `1 + 7.1e-218` 在 float64 里就等于 1

所以数学上值域是开区间 $(0,1)$，浮点里超过 $|z|\approx 37$ 就退化成了闭区间 $[0,1]$。
`test_sigmoid_is_bounded_and_centred` 把这两条都断言了。

## 本地运行

```bash
pip install -r requirements.txt
pytest -v
```

```
collected 6 items
tests/test_logistic_regression.py::test_logistic_regression_on_synthetic_data PASSED
tests/test_logistic_regression.py::test_predict_returns_correct_shape PASSED
tests/test_logistic_regression.py::test_original_cluster_geometry_is_not_linearly_separable PASSED
tests/test_logistic_regression.py::test_sigmoid_is_bounded_and_centred PASSED
tests/test_logistic_regression.py::test_predict_proba_matches_predict_threshold PASSED
tests/test_logistic_regression.py::test_bce_loss_decreases PASSED

6 passed in 1.70s
```

## 参考

- 任务原文：`session-5/practice-pytest-TDD-3.md`
