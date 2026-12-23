# 课程大作业代码

用完整自洽模型（FSCM）和伪弧长法计算 Guduru 波纹面黏附接触的载荷–位移路径，复现报告中的 Fig. 3、Fig. 4、Table 2 和 Table 3。只需要基础 MATLAB，不需要工具箱。

## 运行

在 MATLAB 中打开 `main.m`，按“运行”（F5）。`main.m` 分成 9 节，也可以把光标放在某一节里按 Ctrl+Enter 只运行这一节：

1. 计算 A = 0.1 和 A = 0.5 两条完整路径，保存到 `results.mat`；
2. 打印路径的统计（平衡态个数、极限点个数、Newton 迭代次数、步长范围）和 Table 2 的拉脱力；
3. 四套网格上的拉脱力和收敛阶（Table 3）；
4. 截断半径 rmax 由 10 改为 15 的检查；
5. 数值检查：积分核原函数和 Jacobian；
6. 位移控制：δ 逐步增大，靠近极限点时加载步自动减半，过极限点时跳到别的分支（Fig. 3 和 Fig. 4 的红色虚线）；
7. 在拉脱点所在的褶皱上，比较位移控制和弧长法的矩阵条件数；
8. 画图（Fig. 3），保存为 `fig3.pdf`。想画别的，直接改这一节；
9. 画图（Fig. 4），保存为 `fig4.pdf`。

在 MATLAB R2026a 中，第 1 节两条路径共约 4 分钟。只想重新画图时，先运行 `load('results.mat')`，再运行第 8、9 节。

## 文件

| 文件 | 内容 | 报告中的位置 |
|---|---|---|
| `main.m` | 主程序 | |
| `wavy_lj.m` | L-J 律 p(H) 及其导数 | 式 (10)、(26) |
| `wavy_G.m` | 积分核原函数中的 G(k) | 式 (15) |
| `wavy_fscm_model.m` | 网格、影响矩阵 B、C、zc、弧长权重 | 式 (21)–(23)、(27) |
| `wavy_fscm_residual.m` | 残差 R 和 Jacobian R_H | 式 (24)、(25) |
| `wavy_fscm_curve.m` | 伪弧长法追踪整条路径 | 3.2 节、Algorithm 1 |
| `wavy_fscm_displacement.m` | 位移控制，过极限点时用松弛找到跳跃后的平衡态 | 4.1 节、Fig. 3 和 Fig. 4 |
| `fold_condition.m` | 一个褶皱上两种方法的矩阵条件数 | 4.1 节、Fig. 4 |
| `refine_pull_off.m` | 在细网格上求拉脱力 | 4.2 节、Table 3 |
| `verify_wavy_fig3.m` | 积分核原函数和 Jacobian 的检查 | |

`results.mat` 中的 `curves(j)` 是第 j 个幅值的路径：`U` 的每一列是一个平衡态 [H; delta]，`delta` 和 `P` 是位移和载荷，`res`、`nNewton`、`ds` 是每个平衡态的残差、Newton 迭代次数和步长。`dispCurves` 是第 6 节的位移控制结果，`fold` 是第 7 节的条件数结果。

## 无量纲参数

μ = 5，λ = 0.3，A = 0.1 和 0.5，网格尺寸 dr = 0.01，截断半径 rmax = 10。横坐标是 δ/μ（即 δ/(μz₀)），纵坐标是 P/(πRΔγ)，压力和压缩载荷为正。
