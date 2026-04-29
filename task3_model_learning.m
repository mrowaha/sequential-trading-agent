clear; clc; close all;

B0 = 30;
m0 = 0;
x0 = 5;
M0 = 2;             % 1=Bear, 2=Sideways, 3=Bull

script_dir = fileparts(mfilename('fullpath'));
true_results = load(fullfile(script_dir, 'vi_results.mat'));
V_true = true_results.V;
policy_true = true_results.policy;
V_true_s0 = V_true(x0+1, B0+1, m0+1, M0);
fprintf('True model: V*(s0) = %.4f\n', V_true_s0);

sample_configs = [50, 100, 500, 1000];
T_sample = 500;
num_configs = length(sample_configs);
results = struct();

rng(0);

for ci = 1:num_configs
    num_sample_traj = sample_configs(ci);
    learned_price_trans = environment.learn_price_market_transition(num_sample_traj, T_sample, x0, M0);

    % repeat learning DP with value iteration
    [V_learned_vi, policy_learned_vi] = dp_solver.value_iteration(learned_price_trans);
    % repeat learning DP with policy iteration
    [V_learned_pi, policy_learned_pi] = dp_solver.policy_iteration(learned_price_trans);
    
    % test both policies on true simulator
    num_test_trials = 200;
    T_test = 1000;
    
    bankrupt_learned_vi = zeros(num_test_trials, 1);
    bankrupt_learned_pi = zeros(num_test_trials, 1);
    bankrupt_true = zeros(num_test_trials, 1);
    
    for trial = 1:num_test_trials
        % learned VI policy
        x = x0; B = B0; m = m0; M = M0;
        for k = 1:T_test
            a = policy_learned_vi(x+1, B+1, m+1, M);
            B = B - a * x; m = m + a;
            [x, M] =  environment.market_price_step(x, M);
            if (B + m * x) == 0, bankrupt_learned_vi(trial) = 1; end
        end
        
        % learned PI policy
        x = x0; B = B0; m = m0; M = M0;
        for k = 1:T_test
            a = policy_learned_pi(x+1, B+1, m+1, M);
            B = B - a * x; m = m + a;
            [x, M] = environment.market_price_step(x, M);
            if (B + m * x) == 0, bankrupt_learned_pi(trial) = 1; end
        end
        
        % true policy
        x = x0; B = B0; m = m0; M = M0;
        for k = 1:T_test
            a = policy_true(x+1, B+1, m+1, M);
            B = B - a * x; m = m + a;
            [x, M] = environment.market_price_step(x, M);
            if (B + m * x) == 0, bankrupt_true(trial) = 1; end
        end
    end
    
    % store
    results(ci).num_traj = num_sample_traj;
    results(ci).V_learned_vi_s0 = V_learned_vi(x0+1, B0+1, m0+1, M0);
    results(ci).V_learned_pi_s0 = V_learned_pi(x0+1, B0+1, m0+1, M0);
    results(ci).bankrupt_learned_vi = 100 * sum(bankrupt_learned_vi) / num_test_trials;
    results(ci).bankrupt_learned_pi = 100 * sum(bankrupt_learned_pi) / num_test_trials;
    results(ci).bankrupt_true = 100 * sum(bankrupt_true) / num_test_trials;
    results(ci).policy_agree_vi = 100 * sum(policy_learned_vi(:) == policy_true(:)) / numel(policy_true);
    results(ci).policy_agree_pi = 100 * sum(policy_learned_pi(:) == policy_true(:)) / numel(policy_true);
    results(ci).policy_agree_vi_pi = 100 * sum(policy_learned_vi(:) == policy_learned_pi(:)) / numel(policy_true);
end

fprintf('\n\n========================================\n');
fprintf('TASK 3.3 SUMMARY\n');
fprintf('========================================\n');
fprintf('%-8s | %-12s %-12s %-12s | %-9s %-9s %-9s | %-7s %-7s %-7s\n', ...
    '#Traj', 'V_vi', 'V_pi', 'V_true', ...
    'Agr_vi%', 'Agr_pi%', 'vi=pi%', ...
    'Bnk_vi', 'Bnk_pi', 'Bnk_T');
fprintf('%s\n', repmat('-', 1, 110));

for ci = 1:num_configs
    fprintf('%-8d | %-12.4f %-12.4f %-12.4f | %-9.1f %-9.1f %-9.1f | %-7.1f %-7.1f %-7.1f\n', ...
        results(ci).num_traj, ...
        results(ci).V_learned_vi_s0, results(ci).V_learned_pi_s0, V_true_s0, ...
        results(ci).policy_agree_vi, results(ci).policy_agree_pi, results(ci).policy_agree_vi_pi, ...
        results(ci).bankrupt_learned_vi, results(ci).bankrupt_learned_pi, results(ci).bankrupt_true);
end

save_path = fullfile(fileparts(mfilename('fullpath')), 'task3_3_results.mat');
save(save_path, 'results');
fprintf('\nResults saved to %s\n', save_path);
