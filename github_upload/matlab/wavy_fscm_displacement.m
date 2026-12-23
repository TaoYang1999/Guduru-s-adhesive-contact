function result = wavy_fscm_displacement(model, deltaStart, deltaEnd, dStep)
% WAVY_FSCM_DISPLACEMENT  位移控制：delta 逐步增大，每一步固定 delta 只解 H
% （报告 4.1 节、Fig. 3 和 Fig. 4 的红色虚线）。
%   输入  deltaStart、deltaEnd：起点和终点的位移；dStep：加载步。
%   输出  result.U         每一列是一个平衡态 [H; delta]
%         result.delta、result.P   位移和总载荷
%         result.jump(k)   第 k 个平衡态是不是跳过来的（1 是，0 不是）

delta = deltaStart;
H = newton_fixed_delta(model, model.zc - delta, delta);     % 初值：忽略变形

k = 1;
U(:, k) = [H; delta];
P(k)    = model.a' * wavy_lj(H);
jump(k) = 0;

step = dStep;
while delta < deltaEnd
    [HNew, converged] = newton_fixed_delta(model, H, delta + step);

    if ~converged && step > 1e-6
        step = step/2;                    % 前面就是极限点：加载步减半，再靠近一点
        continue
    end

    k = k + 1;
    if converged
        H = HNew;
        delta = delta + step;
        jump(k) = 0;
    else
        % 已经贴着极限点。再往前加载一点，附近就没有平衡态了，
        % 从现在的 H 出发做松弛，看它会跳到哪个稳定的平衡态。
        delta = delta + dStep/10;
        H = relax(model, H, delta);
        jump(k) = 1;
        step = dStep;                     % 恢复原来的加载步
    end
    U(:, k) = [H; delta];
    P(k)    = model.a' * wavy_lj(H);
end

result.U     = U;
result.delta = U(end, :)';
result.P     = P';
result.jump  = jump';
end


function [H, converged] = newton_fixed_delta(model, H, delta)
% 固定 delta 的 Newton 迭代，矩阵是 R_H，最多 10 次
converged = false;
for it = 0:10
    [R, J] = wavy_fscm_residual(model, [H; delta]);
    if norm(R, inf) < 1e-8
        converged = true;
        return
    end
    H = H - J\R;
end
end


function H = relax(model, H, delta)
% 松弛：让 H 按 dH/dt = -R(H) 演化，直到 R = 0。用隐式 Euler，(I/dt + R_H) dH = -R。
dt = 0.05;
for it = 1:5000
    [R, J] = wavy_fscm_residual(model, [H; delta]);
    if norm(R, inf) < 1e-8
        return
    end
    dH = -(eye(model.n)/dt + J) \ R;
    if max(abs(dH)) > 0.1
        dt = dt/2;                        % 一步变化太大：缩小 dt 重算
    else
        H = H + dH;
        if max(abs(dH)) < 0.03
            dt = min(1.5*dt, 5);          % 变化很小：放大 dt
        end
    end
end
error('松弛没有收敛。');
end
