clear; clc; close all;

script_dir = fileparts(mfilename('fullpath'));
% Load Value Iteration results
vi = load(fullfile(script_dir, 'vi_results.mat'));

% Load Q-learning results
ql = load(fullfile(script_dir, 'qlearning_results.mat'));
fprintf('Loaded Q-learning results.\n');

pg = load(fullfile(script_dir, 'reinforce_results.mat'));
fprintf('Loaded Policy Gradient results.\n');

eval.compare_ql_to_dp(vi.V, vi.policy, ql.Q, fullfile(script_dir, 'ql_vs_dp_comparison.png'));
eval.compare_pg_to_dp(vi.V, vi.policy, pg.policy_rf, fullfile(script_dir, 'pg_vs_dp_comparison.png'));