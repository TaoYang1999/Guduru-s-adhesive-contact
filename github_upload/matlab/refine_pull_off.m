function F = refine_pull_off(model, curve, dr, rmax)
% REFINE_PULL_OFF  在网格 dr 上精确计算拉脱力（报告 4.2 节、Table 3）。
%   model, curve：粗网格（dr = 0.01）的模型和 wavy_fscm_curve 算出的完整路径
%   dr, rmax   ：新网格的网格尺寸和截断半径
%   F          ：拉脱力，即载荷最小值取负
%   思路：不重算整条路径，只在粗网格路径的拉脱点附近计算。固定一个单元的间隙
%   （控制间隙）求平衡态，再用 fminbnd 找使载荷 P 最小的控制间隙。

% 1. 粗网格路径上载荷最小的平衡态 k
[~, k] = min(curve.P);

% 2. 控制单元：第 k-3 到 k+3 个平衡态之间间隙变化最大的单元
%    只看 0.05 <= H <= 5 的单元（排除已接触和离得很远的单元）
H = curve.U(1:end-1, :);
change = abs(H(:, k+3) - H(:, k-3));
change(H(:, k) > 5 | H(:, k) < 0.05) = 0;
[~, mOld] = max(change);
centreOld = (model.r(1:end-1) + model.r(2:end)) / 2;     % 粗网格单元中点

% 3. 新网格的模型，以及同一半径处的控制单元 m
fine = wavy_fscm_model(dr, model.A, model.mu, model.lambda, rmax);
centre = (fine.r(1:end-1) + fine.r(2:end)) / 2;
[~, m] = min(abs(centre - centreOld(mOld)));

% 4. 把第 k-8 到 k+8 个平衡态插值到新网格上，作为 Newton 迭代的初值
seeds = zeros(fine.n + 1, 17);
for j = 1:17
    u = curve.U(:, k-9+j);
    wOld = u(1:end-1) + u(end) - model.zc;                % 表面位移 w = H + delta - zc
    wNew = interp1(centreOld, wOld, centre, 'linear', 'extrap');
    outer = centre > centreOld(end);                      % 超出粗网格范围的单元（rmax 变大时）
    wNew(outer) = wOld(end) * centreOld(end) ./ centre(outer);   % 位移按 1/r 衰减
    seeds(:, j) = [fine.zc - u(end) + wNew; u(end)];
end

% 5. 在这些初值的控制间隙范围内，用 fminbnd 求 P 的最小值
lo = min(seeds(m, :));
hi = max(seeds(m, :));
loadAtGap = @(target) load_at_gap(fine, seeds, m, target);
[~, Pmin] = fminbnd(loadAtGap, lo, hi, optimset('TolX', 2e-8));
F = -Pmin;
end


function P = load_at_gap(model, seeds, m, target)
% 第 m 个单元的间隙固定为 target 时的平衡载荷 P。
% 从控制间隙最接近 target 的初值出发，求解 [R; H_m - target] = 0。
[~, j] = min(abs(seeds(m, :) - target));
u = seeds(:, j);
n = model.n;
e = zeros(1, n+1);
e(m) = 1;                                   % 加边矩阵的最后一行
for iter = 1:24
    [R, J] = wavy_fscm_residual(model, u);
    F = [R; u(m) - target];
    if norm(F, inf) < 3e-10
        break
    end
    du = -[J, ones(n,1); e] \ F;            % Newton 方程
    u = u + du;
end
P = model.a' * wavy_lj(u(1:n));
end
