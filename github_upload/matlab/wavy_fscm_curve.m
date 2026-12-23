function result = wavy_fscm_curve(model)
% WAVY_FSCM_CURVE  用伪弧长法追踪整条平衡路径（报告 3.2 节、Algorithm 1）。
%   输入  model：wavy_fscm_model 建立的模型。
%   输出  result，每个平衡态对应：
%     U(:,k)       平衡态 u = [H; delta]
%     delta(k)     位移 delta
%     P(k)         总载荷 P
%     res(k)       平衡残差 max|R|
%     nNewton(k)   得到这个平衡态用的 Newton 迭代次数
%     ds(k)        下一步要用的步长

% ---------- 算法参数（报告 Table 1）----------
ds      = 0.08;    % 初始步长
dsMax   = 0.12;    % 最大步长
dsMin   = 2e-5;    % 最小步长，再小就认为追踪失败
tol     = 1e-8;    % Newton 收敛容差
dHMax   = 0.4;     % 一步内间隙的最大变化，式 (33)
dpMax   = 0.16;    % 一步内压力的最大变化，式 (34)
epsMax  = 0.30;    % 校正量与步长之比 ε 的上限，式 (35)
epsUp   = 0.06;    % ε 和 Δp 都小于这两个值时放大步长，式 (36)
dpUp    = 0.09;
epsDown = 0.20;    % ε 大于这个值时缩小步长
gUp     = 1.18;    % 放大倍数
gDown   = 0.8;     % 缩小倍数

n = model.n;
w = model.w;       % 加权范数的权重，式 (27)

% ---------- 1. 初始平衡态：delta = -25，两表面相距很远 ----------
% delta 固定，只对 H 做普通 Newton 迭代
delta0 = -25;
H = model.zc - delta0;                 % 初值：忽略变形
for it = 1:20
    [R, J] = wavy_fscm_residual(model, [H; delta0]);
    if norm(R, inf) < 2e-10
        break
    end
    H = H - J\R;
end
u = [H; delta0];

% ---------- 2. 初始切线：沿 delta 增大的方向 ----------
% 由 R_H*dH + d(delta) = 0，取 d(delta) = 1，得 dH = -R_H \ 1
[~, J] = wavy_fscm_residual(model, u);
tau = [-J\ones(n,1); 1];
tau = tau / weighted_norm(tau, w);

% 存放结果（12000 步足够用）
maxSteps = 12000;
U       = zeros(n+1, maxSteps);
deltas  = zeros(maxSteps, 1);
P       = zeros(maxSteps, 1);
res     = zeros(maxSteps, 1);
nNewton = zeros(maxSteps, 1);
dsList  = zeros(maxSteps, 1);

nIter = 0;
k = 0;
while true
    % ---------- 记录当前平衡态 ----------
    k = k + 1;
    U(:, k)    = u;
    deltas(k)  = u(end);
    P(k)       = model.a' * wavy_lj(u(1:n));          % 总载荷，式 (23)
    res(k)     = norm(wavy_fscm_residual(model, u), inf);
    nNewton(k) = nIter;
    dsList(k)  = ds;
    if mod(k-1, 50) == 0
        fprintf('A = %.1f, step %d, delta/mu = %.4f, P = %.6f\n', ...
                model.A, k-1, deltas(k)/model.mu, P(k));
    end

    % 停止条件：压得足够深
    if deltas(k)/model.mu > 5.6 && P(k) > 4.5
        break
    end

    % ---------- 3. 新切线：解加边方程组，式 (29) ----------
    [~, J] = wavy_fscm_residual(model, u);
    M = [J, ones(n,1); (tau .* w)'];
    v = M \ [zeros(n,1); 1];
    tau = v / weighted_norm(v, w);

    % ---------- 4. 预测–校正；不满足条件就把步长减半重来 ----------
    while true
        uPred = u + ds*tau;                                       % 预测点
        [uNew, nIter, converged] = newton_corrector(model, uPred, tau, tol);
        if converged
            dH = max(abs(uNew(1:n) - u(1:n)));                    % 式 (33)
            dp = max(abs(wavy_lj(uNew(1:n)) - wavy_lj(u(1:n))));  % 式 (34)
            epsilon = weighted_norm(uNew - uPred, w) / ds;        % 式 (32)
            if dH <= dHMax && dp <= dpMax && epsilon <= epsMax
                break                                             % 接受这一步
            end
        end
        ds = ds/2;
        if ds < dsMin
            error('步长小于 dsMin，路径追踪失败（第 %d 步）。', k);
        end
    end
    u = uNew;

    % ---------- 5. 更新步长，式 (36) ----------
    if epsilon < epsUp && dp < dpUp
        ds = min(gUp*ds, dsMax);       % 路径平直：放大步长
    elseif epsilon > epsDown
        ds = gDown*ds;                 % 路径弯曲：缩小步长
    end
end

result.U       = U(:, 1:k);
result.delta   = deltas(1:k);
result.P       = P(1:k);
result.res     = res(1:k);
result.nNewton = nNewton(1:k);
result.ds      = dsList(1:k);
fprintf('A = %.1f 完成：%d 个平衡态，拉脱力 -min P = %.6f\n', model.A, k, -min(result.P));
end


function [u, nIter, converged] = newton_corrector(model, uPred, tau, tol)
% 从预测点 uPred 出发，用 Newton 法求解 F = [R; g] = 0，式 (30)、(31)。
% g 是超平面约束，式 (28)：校正只在过预测点、与切线正交的超平面上进行。
n = model.n;
w = model.w;
u = uPred;
converged = false;
for nIter = 0:25
    [R, J] = wavy_fscm_residual(model, u);
    g = sum(tau .* w .* (u - uPred));
    F = [R; g];
    err = norm(F, inf);
    if err < tol
        converged = true;
        return
    end

    M = [J, ones(n,1); (tau .* w)'];   % 加边矩阵，式 (31)
    du = -M \ F;                       % Newton 方程 M*du = -F

    % 回溯线搜索：试 alpha = 1, 1/2, 1/4, ...，直到残差下降
    % 同时要求所有间隙 H > -0.85，保证 L-J 距离 1+H 为正
    alpha = 1;
    found = false;
    for ls = 1:14
        uTry = u + alpha*du;
        if min(uTry(1:n)) > -0.85
            RTry = wavy_fscm_residual(model, uTry);
            gTry = sum(tau .* w .* (uTry - uPred));
            if norm([RTry; gTry], inf) < err
                found = true;
                break
            end
        end
        alpha = alpha/2;
    end
    if ~found
        return                         % 线搜索失败：converged = false，外面会减小步长
    end
    u = uTry;
end
end


function value = weighted_norm(v, w)
% 加权范数，式 (27)：sqrt( v_H'*W*v_H + v_delta^2 )
value = sqrt(sum(w .* v.^2));
end
