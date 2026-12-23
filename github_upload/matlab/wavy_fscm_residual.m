function [R, J] = wavy_fscm_residual(model, u)
% WAVY_FSCM_RESIDUAL  平衡方程的残差 R（报告式 (24)）和 Jacobian J = R_H（式 (25)）。
%   u = [H; delta]：前 n 个是各单元的间隙，最后一个是位移 delta。

H = u(1:end-1);
delta = u(end);
[p, dp] = wavy_lj(H);

R = H + delta - model.zc - model.C*p;        % 式 (24)，平衡时 R = 0
J = eye(model.n) - model.C .* dp';           % 式 (25)：C 的第 j 列乘以 p'(H_j)
end
