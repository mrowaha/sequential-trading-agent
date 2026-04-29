clear; clc; close all;
% load either value iteration or policy iteration results (both produce the same optimal policy)
vi_results_file = 'vi_results.mat';
pi_results_file = 'pi_results.mat';
script_dir = fileparts(mfilename('fullpath'));
results_vi = load(fullfile(script_dir, vi_results_file));
results_pi = load(fullfile(script_dir, pi_results_file));
% can now access V and policy for a given DP
agree = 100 * sum(results_vi.policy(:) == results_pi.policy(:)) / numel(results_vi.policy);
fprintf('Loaded DP results. Agreement = %.2f%%\n', agree);

eval.simulate_and_compare(results_vi.V, results_vi.policy, fullfile(script_dir,'task3_2_results.png'));