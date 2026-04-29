function [] = compare_pg_to_dp(V_truth, policy_truth, policy_pg, plot_file)

  fprintf("Comparing Reinforce to DP\n")

  [x_bar, B_max, m_max, gamma] = environment.constraint_params();
  num_markets = 3;
  rng(42); % for result reproduction

  num_samples = 35343;
  num_rollouts = 20;
  T_rollout = 200;

  % Generate random states but avoid x=0 since it's absorbing with V=0
  xs = randi([1, x_bar], num_samples, 1);
  Bs = randi([0, B_max], num_samples, 1);
  ms = randi([0, m_max], num_samples, 1);
  Ms = randi([1, num_markets], num_samples, 1);

  V_true = zeros(num_samples, 1);
  V = zeros(num_samples, 1);
  a_true = zeros(num_samples, 1);
  a = zeros(num_samples, 1);

  eval_interval = 5000
  for i = 1:num_samples
      if mod(i, eval_interval) == 0
        fprintf(" Iter %d\n", i)
      end
      x0_s = xs(i); B0_s = Bs(i); m0_s = ms(i); M0_s = Ms(i);

      % VI value and action
      V_true(i) = V_truth(x0_s+1, B0_s+1, m0_s+1, M0_s);
      a_true(i) = policy_truth(x0_s+1, B0_s+1, m0_s+1, M0_s);

      % PG value: estimate V^pi via Monte Carlo rollouts of learned policy
      a(i) = policy_pg(x0_s+1, B0_s+1, m0_s+1, M0_s);
      returns_i = zeros(num_rollouts, 1);
      for r = 1:num_rollouts
          x = x0_s; B = B0_s; m = m0_s; M = M0_s;
          G = 0;
          disc = 1;
          for k = 1:T_rollout
              if x == 0, break; end
              act = policy_pg(x+1, B+1, m+1, M);
              B_n = B - act*x;
              m_n = m + act;
              [x_n, M_n] = environment.market_price_step(x, M);
              reward = m_n * (x_n - x);
              G = G + disc * reward;
              disc = disc * gamma;
              x = x_n; B = B_n; m = m_n; M = M_n;
          end
          returns_i(r) = G;
      end
      V(i) = mean(returns_i);
  end

  value_errors = V - V_true;
  action_agree = sum(a == a_true);
  fprintf('\n=== Comparison over %d random states ===\n', num_samples);
  fprintf('  V* mean:        %.4f\n', mean(V_true));
  fprintf('  Model mean:     %.4f\n', mean(V));
  fprintf('  RMSE:           %.4f\n', sqrt(mean(value_errors.^2)));
  fprintf('  Action agree:   %d/%d (%.1f%%)\n', action_agree, num_samples, 100*action_agree/num_samples);

  figure('Position', [50, 50, 1200, 400]);

  % Plot 1: V* vs V_PG scatter
  subplot(1, 3, 1);
  scatter(V_true, V, 30, 'b', 'filled', 'MarkerFaceAlpha', 0.6); hold on;
  mn = min([V_true; V]); mx = max([V_true; V]);
  plot([mn mx], [mn mx], 'r--', 'LineWidth', 2);
  xlabel('V* (DP)'); ylabel('V^\pi (PG)');
  title('Value Comparison');
  legend('States', 'Perfect match', 'Location', 'best');
  grid on; axis equal;

  % Plot 2: Error distribution
  subplot(1, 3, 2);
  histogram(value_errors, 20, 'FaceColor', [0.3 0.5 0.8]);
  xline(0, 'r--', 'LineWidth', 2);
  xlabel('V_{PG} - V*'); ylabel('Count');
  title(sprintf('Value Error Distribution (RMSE=%.2f)', sqrt(mean(value_errors.^2))));
  grid on;

  % Plot 3: Error vs V*
  subplot(1, 3, 3);
  scatter(V_true, value_errors, 30, 'b', 'filled', 'MarkerFaceAlpha', 0.6); hold on;
  yline(0, 'r--', 'LineWidth', 2);
  xlabel('V* (DP)'); ylabel('V_{PG} - V*');
  title('Error vs True Value');
  grid on;

  sgtitle('Policy Gradient vs DP: Value Comparison across Random States');
  saveas(gcf, plot_file);
  fprintf('\nFigure saved.\n');
end