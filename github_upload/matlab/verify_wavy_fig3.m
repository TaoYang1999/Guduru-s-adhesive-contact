function verify_wavy_fig3(model, curve)
% VERIFY_WAVY_FIG3  两个独立的数值检查。
%   检查 1：积分核原函数。用 integral 直接对奇异积分核积分，
%           与原函数给出的 2r*G(b/r) 比较（式 (17)），检查 wavy_G 是否正确。
%   检查 2：Jacobian。在路径的拉脱点上与中心差分比较，检查式 (25) 是否正确。
%   输入 model, curve：wavy_fscm_model 的模型和 wavy_fscm_curve 算出的路径。

% ---------- 检查 1：积分核原函数 ----------
% 积分核 (4/π)*t/(r+t)*K(κ)，κ^2 = 4rt/(r+t)^2，在 t = r 处对数奇异。
% t 非常接近 r 时 κ^2 会舍入成 1，K = Inf，所以把 κ^2 限制在 1-eps 以下。
kernel = @(t, r) 4/pi * t./(r+t) .* ellipke(min(4*r*t./(r+t).^2, 1-eps));
rb = [0.12 0.8;      % 三组 (r, b)：奇点 t = r 在积分区间 [0, b] 内部、
      0.8  0.4;      %              在区间外、
      0.4  0.4];     %              在区间端点
fprintf('检查 1：积分核原函数\n');
for j = 1:3
    r = rb(j,1);
    b = rb(j,2);
    if r < b         % 奇点在区间内部：在 t = r 处分成两段积分
        I = integral(@(t) kernel(t,r), 0, r) + integral(@(t) kernel(t,r), r, b);
    else
        I = integral(@(t) kernel(t,r), 0, b);
    end
    Iexact = 2*r*wavy_G(b/r);
    fprintf('  r = %.2f, b = %.2f：数值积分 %.10f，原函数 %.10f，差 %.1e\n', ...
            r, b, I, Iexact, abs(I - Iexact));
end

% ---------- 检查 2：Jacobian ----------
% 沿随机方向 d 做中心差分 [R(u+h*d) - R(u-h*d)]/(2h)，应等于 R_H*d_H + d_delta
[~, k] = min(curve.P);               % 拉脱点
u = curve.U(:, k);
[~, J] = wavy_fscm_residual(model, u);
rng(1);                              % 固定随机种子，每次结果一样
d = randn(model.n + 1, 1);
h = 1e-5;
fd = (wavy_fscm_residual(model, u + h*d) - wavy_fscm_residual(model, u - h*d)) / (2*h);
exact = J*d(1:end-1) + d(end);       % R 对 delta 的导数是 1
fprintf('检查 2：Jacobian 与中心差分的相对差 %.1e\n', max(abs(fd - exact)) / max(abs(exact)));
end
