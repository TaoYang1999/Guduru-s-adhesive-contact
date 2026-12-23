function model = wavy_fscm_model(dr, A, mu, lambda, rmax)
% WAVY_FSCM_MODEL  建立离散模型（报告 3.1 节）。
%   输入：dr 细网格尺寸，A 波纹幅值，mu Tabor 参数，lambda 波长，rmax 截断半径。
%   输出 model 的主要字段：
%     r    节点半径（列向量）       n    单元数
%     C    单元柔度矩阵（n×n）      zc   单元中点处的压头形貌，式 (22)
%     a    a_i = r_{i+1}^2 - r_i^2，算总载荷 P 用，式 (23)
%     w    弧长范数的权重：前 n 个是 W 的对角元，最后一个 1 对应 delta，式 (27)

% 径向节点：[0, 7.5] 上间距 dr（接触区在这里），[7.5, rmax] 上间距 0.05
rFine   = linspace(0, 7.5, round(7.5/dr) + 1)';
rCoarse = linspace(7.5, rmax, round((rmax - 7.5)/0.05) + 1)';
r = [rFine; rCoarse(2:end)];
N = length(r);                     % 节点数
n = N - 1;                         % 单元数

% 影响矩阵 B（N×n），式 (21)：B(i,j) 是单元 j 上的单位压力在节点 i 产生的表面位移
B = zeros(N, n);
B(1, :) = 2*mu^1.5 * diff(r)';                 % 中心节点 r = 0
for i = 2:N
    G = wavy_G(r / r(i));                      % 所有节点处的 G(r_j / r_i)
    B(i, :) = 2*mu^1.5 * r(i) * diff(G)';      % G(r_{j+1}/r_i) - G(r_j/r_i)
end

% 压头形貌：球面 + 波纹，式 (9)
z = r.^2/2 + A*(1 - cos(2*pi*r/lambda));

% 单元平均：相邻两个节点取平均，式 (22)
C  = (B(1:end-1, :) + B(2:end, :)) / 2;
zc = (z(1:end-1) + z(2:end)) / 2;

model.r  = r;
model.n  = n;
model.C  = C;
model.zc = zc;
model.a  = diff(r.^2);
model.w  = [diff(r)/rmax; 1];
model.A  = A;
model.mu = mu;
model.lambda = lambda;
model.dr   = dr;
model.rmax = rmax;
end
