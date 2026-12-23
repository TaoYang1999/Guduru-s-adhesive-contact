function fold = fold_condition(model, curve, dispCurve)
% FOLD_CONDITION  在拉脱点所在的褶皱上，比较两种方法的矩阵条件数（报告 4.1 节、Fig. 4）。
%   弧长法：  H 和 delta 一起解，Newton 的矩阵是加边矩阵，式 (31)
%   位移控制：delta 给定，只解 H，Newton 的矩阵是 R_H，式 (25)
%   两种方法都在自己算出来的平衡态上取值。
%   输入  curve：弧长法的路径；dispCurve：位移控制的路径。
%   输出  fold.sArc、fold.condArc     弧长法：平衡态的弧长坐标和条件数
%         fold.sDisp、fold.condDisp   位移控制：同上，跳跃的地方用 NaN 隔开
%         fold.sLimit                 两个极限点的弧长坐标
%         fold.sLand                  位移控制跳跃后落点的弧长坐标

n = model.n;
w = model.w;

% ---------- 1. 找到这个褶皱 ----------
kLimit = find(diff(sign(diff(curve.delta))) ~= 0) + 1;    % 所有极限点的编号
[~, kPull] = min(curve.P);                                % 拉脱点的编号
k2 = max(kLimit(kLimit < kPull));                         % 拉脱点前面最近的极限点
k1 = max(kLimit(kLimit < k2));                            % 再往前一个极限点
kEnd = k2 + 35;                                           % 过了 k2 再多取 35 个平衡态

% 位移控制第 1 次跳跃落到这个褶皱上，走到极限点 k1，第 2 次跳跃落到 k2 之后的分支上
j  = find(dispCurve.jump == 1);
i1 = j(1) : j(2)-1;
i2 = j(2) : j(3)-1;
i2 = i2(dispCurve.delta(i2) <= curve.delta(kEnd));

% 弧长法路径上，两次落点后面的第一个平衡态
kLand1 = find(curve.delta(1:k1)   < dispCurve.delta(j(1)), 1, 'last') + 1;
kLand2 = find(curve.delta(1:kEnd) < dispCurve.delta(j(2)), 1, 'last') + 1;
kArc = kLand1 : kEnd;

% ---------- 2. 弧长坐标：从整条路径的起点 delta = -25 算起 ----------
s = path_length(curve.U, w);
U1 = dispCurve.U(:, i1);
U2 = dispCurve.U(:, i2);
s1 = s(kLand1) - weighted_norm(curve.U(:,kLand1) - U1(:,1), w) + path_length(U1, w);
s2 = s(kLand2) - weighted_norm(curve.U(:,kLand2) - U2(:,1), w) + path_length(U2, w);

% ---------- 3. 弧长法的条件数 ----------
condArc = zeros(length(kArc), 1);
for i = 1:length(kArc)
    k = kArc(i);
    [~, J] = wavy_fscm_residual(model, curve.U(:, k));

    % 单位切线，式 (29)。最后一行只用来定方向，这里用上一步走过的增量 du
    du = curve.U(:, k) - curve.U(:, k-1);
    v = [J, ones(n,1); (du .* w)'] \ [zeros(n,1); 1];
    tau = v / weighted_norm(v, w);

    M = [J, ones(n,1); (tau .* w)'];                      % 加边矩阵，式 (31)
    condArc(i) = cond(M);
end

% ---------- 4. 位移控制的条件数 ----------
fold.sArc     = s(kArc);
fold.condArc  = condArc;
fold.sDisp    = [s1; NaN; s2];
fold.condDisp = [cond_RH(model, U1); NaN; cond_RH(model, U2)];
fold.sLimit   = [s(k1), s(k2)];
fold.sLand    = s2(1);
end


function c = cond_RH(model, U)
% U 的每一列是一个平衡态，算每个平衡态上 R_H 的条件数
m = size(U, 2);
c = zeros(m, 1);
for i = 1:m
    [~, J] = wavy_fscm_residual(model, U(:, i));          % J = R_H
    c(i) = cond(J);
end
end


function s = path_length(U, w)
% 沿路径的弧长：相邻两个平衡态之间的距离累加，第一个平衡态处为 0
dU = diff(U, 1, 2);
s = [0; cumsum(sqrt(sum(w .* dU.^2, 1)))'];
end


function value = weighted_norm(v, w)
% 加权范数，式 (27)
value = sqrt(sum(w .* v.^2));
end
