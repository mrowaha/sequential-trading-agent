clear; clc; close all;

fprintf('Task 3.1.2: Policy Iteration\n');
file_name = 'pi_results.mat';
B0 = 30; % initial budget
m0 = 0; % initial holdings
x0 = 5; % initial price
M0 = 2; % initial market state: 1=Bear, 2=Sideways, 3=Bull

fprintf('computing price-market transitions\n');
price_trans = environment.compute_price_market_transitions(); % price-market transitions P(x', M' | x, M)

fprintf('starting Policy Iteration\n');

tic;
[V, policy] = dp_solver.policy_iteration(price_trans);
pi_time = toc;

fprintf('Policy Iteration time: %.2f seconds\n', pi_time);
fprintf('V*(s0) = %.4f\n', V(x0+1, B0+1, m0+1, M0));
fprintf('pi*(s0) = %d (action at initial state)\n', policy(x0+1, B0+1, m0+1, M0));

save_path = fullfile(fileparts(mfilename('fullpath')), file_name);
save(save_path, 'V', 'policy');
fprintf('\nResults saved to %s\n', save_path);