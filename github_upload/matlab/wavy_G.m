function G = wavy_G(k)
% WAVY_G  积分核原函数中的函数 G(k)，报告式 (15)：
%   G(k) = [ (1+k)*E(κ) - (1-k)*K(κ) ] / π，  κ = 2*sqrt(k)/(1+k)
%   K、E 是第一类、第二类完全椭圆积分。k 是比值 t/r，可以是向量。

m = 4*k ./ (1+k).^2;              % MATLAB 的 ellipke 要输入 m = κ^2
[K, E] = ellipke(m);
G = ((1+k).*E - (1-k).*K) / pi;   % 式 (15)
G(k == 1) = 2/pi;                 % k = 1（t = r）时 K 为无穷大，(1-k)K 算出来是 NaN，
                                  % 这一项的极限是 0，所以直接取 G(1) = 2/π
end
