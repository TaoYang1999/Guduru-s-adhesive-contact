%% main.m —— 计算报告中的所有结果

clear; clc; close all;

mu     = 5;               % Tabor 参数
lambda = 0.3;             % 波纹波长
rmax   = 10;              % 截断半径
dr     = 0.01;            % 径向网格尺寸
amplitudes = [0.1, 0.5];  % 两个波纹幅值

%% 1. 两条完整的载荷–位移路径（Fig. 3）
for j = 1:2
    models(j) = wavy_fscm_model(dr, amplitudes(j), mu, lambda, rmax);
    curves(j) = wavy_fscm_curve(models(j));
end
save('results.mat', 'curves', 'amplitudes', 'mu');

%% 2. 路径的统计和拉脱力（4.1 和 4.2 节、Table 2）
FZhu = [1.662, 2.334];    % Zhu 等人（2021）给出的拉脱力
for j = 1:2
    c = curves(j);
    nLimit = sum(diff(sign(diff(c.delta))) ~= 0);   % delta 增减方向改变的次数 = 极限点个数
    Fpath  = -min(c.P);                             % 拉脱力 = 载荷最小值取负
    fprintf('\nA = %.1f\n', amplitudes(j));
    fprintf('  平衡态 %d 个，极限点 %d 个，最大残差 %.2e\n', numel(c.P), nLimit, max(c.res));
    fprintf('  Newton 迭代次数：平均 %.1f，最多 %d\n', mean(c.nNewton(2:end)), max(c.nNewton));
    fprintf('  步长范围：%.1e 到 %.2f\n', min(c.ds), max(c.ds));
    fprintf('  拉脱力 %.5f（Zhu 等人 %.3f，相差 %+.3f%%）\n', Fpath, FZhu(j), 100*(Fpath/FZhu(j) - 1));
end

%% 3. 拉脱力的网格加密（4.2 节、Table 3）
drList = [0.02, 0.01, 0.005, 0.0025];
F = zeros(4, 2);          % F(i,j)：第 i 套网格、第 j 个幅值的拉脱力
for j = 1:2
    for i = 1:4
        F(i,j) = refine_pull_off(models(j), curves(j), drList(i), rmax);
    end
end

% 用最细的三套网格算收敛阶 q：网格减半一次，变化量缩小为 2^(-q)
F1 = F(2,:);  F2 = F(3,:);  F3 = F(4,:);
q = log2((F2 - F1) ./ (F3 - F2));

fprintf('\n网格加密（Table 3）\n');
fprintf('  %8s %12s %12s\n', 'dr', 'A = 0.1', 'A = 0.5');
for i = 1:4
    fprintf('  %8.4f %12.6f %12.6f\n', drList(i), F(i,1), F(i,2));
end
fprintf('  %8s %12.2f %12.2f\n', '收敛阶', q(1), q(2));

%% 4. 截断半径：dr = 0.005 时 rmax 由 10 改为 15
fprintf('\n截断半径 rmax = 10 -> 15（dr = 0.005）\n');
for j = 1:2
    F15 = refine_pull_off(models(j), curves(j), 0.005, 15);
    fprintf('  A = %.1f：拉脱力变化 %+.3f%%\n', amplitudes(j), 100*(F15/F(3,j) - 1));
end

%% 5. 数值检查：积分核原函数和 Jacobian
fprintf('\n');
verify_wavy_fig3(models(1), curves(1));

%% 6. 位移控制（4.1 节、Fig. 3 和 Fig. 4 的红色虚线）
% delta 逐步增大，加载步是 delta/mu = 0.01，靠近极限点时自动减半；过极限点时跳到别的分支
deltaStart = [-2, -3]*mu;
deltaEnd   = [ 4,  5]*mu;
for j = 1:2
    dispCurves(j) = wavy_fscm_displacement(models(j), deltaStart(j), deltaEnd(j), 0.01*mu);
    fprintf('\n位移控制，A = %.1f：跳跃 %d 次，载荷最小值 %.4f\n', ...
            amplitudes(j), sum(dispCurves(j).jump), min(dispCurves(j).P));
end
save('results.mat', 'dispCurves', '-append');

%% 7. 拉脱点所在褶皱上的矩阵条件数（4.1 节、Fig. 4）
fold = fold_condition(models(1), curves(1), dispCurves(1));
save('results.mat', 'fold', '-append');
fprintf('\n褶皱上的条件数，A = 0.1\n');
fprintf('  位移控制：%.1e 到 %.1e\n', min(fold.condDisp), max(fold.condDisp));
fprintf('  弧长法：  %.1e 到 %.1e\n', min(fold.condArc), max(fold.condArc));

%% 8. 画图（Fig. 3）：载荷–位移曲线
blue = [0.12 0.37 0.66];
red  = [0.75 0 0];
gray = [0.6 0.6 0.6];

figure('Units', 'centimeters', 'Position', [3 3 18 9]);
limits = [-2 4 -2 2;      % A = 0.1 的坐标范围 [xmin xmax ymin ymax]
          -3 5 -3 4];     % A = 0.5
names = 'ab';
for j = 1:2
    lim = limits(j,:);
    subplot(1, 2, j);
    h1 = plot(curves(j).delta/mu, curves(j).P, '-', 'Color', blue, 'LineWidth', 1);
    hold on;
    h2 = plot(dispCurves(j).delta/mu, dispCurves(j).P, '--', 'Color', red, 'LineWidth', 1);
    plot(lim([1 2 2]), lim([4 4 3]), 'k-');    % 上边和右边只画边框线，不要刻度
    axis(lim);
    box off;
    set(gca, 'TickDir', 'in', 'XMinorTick', 'on', 'YMinorTick', 'on', ...
             'XTick', lim(1):lim(2), 'YTick', lim(3):lim(4), 'FontName', 'Times New Roman');
    xlabel('\delta/(\mu z_0)');
    ylabel('P/(\pi R \Delta\gamma)');
    title(sprintf('(%s) A = %.1f', names(j), amplitudes(j)), 'FontWeight', 'normal');
end
legend([h1 h2], {'arc-length method', 'displacement control'}, ...
       'Location', 'northwest', 'Box', 'off');          % 图例放在 (b) 左上角的空白处

% 在 (a) 里放大一个褶皱：黑点是弧长法算出来的平衡态，黑圈是极限点
c = curves(1);
kLimit = find(diff(sign(diff(c.delta))) ~= 0) + 1;       % 所有极限点的编号
win = [-0.825 -0.46 -1.69 -1.37];              % 放大的范围 [xmin xmax ymin ymax]
subplot(1, 2, 1);
rectangle('Position', [win(1), win(3), win(2)-win(1), win(4)-win(3)]);
plot([win(1) -1.79], [win(4) 0.18], '--', 'Color', gray);    % 两条引线
plot([win(2)  1.72], [win(4) 0.18], '--', 'Color', gray);

p = get(gca, 'Position');                      % 小图的位置按 (a) 的位置来算
axes('Position', [p(1)+0.035*p(3), p(2)+0.545*p(4), 0.585*p(3), 0.425*p(4)]);
plot(c.delta/mu, c.P, '-', 'Color', blue);
hold on;
plot(dispCurves(1).delta/mu, dispCurves(1).P, '--', 'Color', red);
plot(c.delta/mu, c.P, 'k.', 'MarkerSize', 6);
plot(c.delta(kLimit)/mu, c.P(kLimit), 'ko', 'MarkerSize', 7);
axis(win);
box on;
set(gca, 'XTick', [], 'YTick', []);
exportgraphics(gcf, 'fig3.pdf');

%% 9. 画图（Fig. 4）：条件数对比
figure('Units', 'centimeters', 'Position', [3 3 12 8]);
x1 = fold.sLimit(1);
x2 = fold.sLimit(2);
x3 = fold.sLand;
xLim = [floor(fold.sArc(1)), ceil(fold.sArc(end))];
fill([x1 x3 x3 x1], [1e4 1e4 1e8 1e8], [0.93 0.93 0.93], 'EdgeColor', 'none');    % 位移控制走不到的一段
hold on;
h1 = plot(fold.sDisp, fold.condDisp, 'o--', 'Color', red, 'MarkerFaceColor', red, 'MarkerSize', 3);
h2 = plot(fold.sArc, fold.condArc, 's-', 'Color', blue, 'MarkerFaceColor', blue, 'MarkerSize', 3);
plot([x1 x1], [1e4 1e8], ':', 'Color', gray);
plot([x2 x2], [1e4 1e8], ':', 'Color', gray);
text(x1+0.05, 5e7, 'limit point', 'FontName', 'Times New Roman');
text(x2+0.05, 5e7, 'limit point', 'FontName', 'Times New Roman');
text((x1+x3)/2, 3e6, 'not reached by', 'HorizontalAlignment', 'center', ...
     'BackgroundColor', [0.93 0.93 0.93], 'FontName', 'Times New Roman');
text((x1+x3)/2, 1.3e6, 'displacement control', 'HorizontalAlignment', 'center', ...
     'BackgroundColor', [0.93 0.93 0.93], 'FontName', 'Times New Roman');
plot(xLim([1 2 2]), [1e8 1e8 1e4], 'k-');      % 上边和右边的边框线
axis([xLim 1e4 1e8]);
box off;
set(gca, 'YScale', 'log', 'TickDir', 'in', 'Layer', 'top', 'FontName', 'Times New Roman');
xlabel('arc length s along the path');
ylabel('condition number');
legend([h1 h2], {'displacement control', 'arc-length method'}, ...
       'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off');
exportgraphics(gcf, 'fig4.pdf');
