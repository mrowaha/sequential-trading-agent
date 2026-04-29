script_dir = fileparts(mfilename('fullpath'));
load(fullfile(script_dir, 'task3_3_results.mat'));

figure('Position', [50, 50, 600, 400]);
semilogx([results.num_traj], [results.policy_agree_vi], 'bo-', 'LineWidth', 2); hold on;
semilogx([results.num_traj], [results.policy_agree_pi], 'rs-', 'LineWidth', 2);
semilogx([results.num_traj], [results.policy_agree_vi_pi], 'k^--', 'LineWidth', 2, 'Color', [0.8, 0.8, 0.8]);
xlabel('Number of Sample Trajectories');
ylabel('Policy Agreement (%)');
title('Task 3.3: Policy Agreement vs Sample Size');
legend('Learned VI vs True', 'Learned PI vs True', 'Learned VI vs Learned PI', 'Location', 'best');
saveas(gcf, fullfile(script_dir, 'task3_3_results.png'));
grid on; ylim([0 100]);