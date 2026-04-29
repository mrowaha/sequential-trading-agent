function [] = compare_ql_to_dp(V_truth, policy_truth, V_check, plot_file)
  [x_bar, B_max, m_max, ~] = environment.constraint_params();

  num_markets = 3;
  a_offset = m_max + 1;

  rng(42); % for result reproduction
  num_samples = 35343; % compare all states

  % Generate random states but avoid x=0 since it's absorbing with V=0
  xs = randi([1, x_bar], num_samples, 1);
  Bs = randi([0, B_max], num_samples, 1);
  ms = randi([0, m_max], num_samples, 1);
  Ms = randi([1, num_markets], num_samples, 1);

  V_true = zeros(num_samples, 1);
  V = zeros(num_samples, 1);
  a_true = zeros(num_samples, 1);
  a = zeros(num_samples, 1);

  for i = 1:num_samples
      x = xs(i); B = Bs(i); m = ms(i); M = Ms(i);
      
      % VI value and action
      V_true(i) = V_truth(x+1, B+1, m+1, M);
      a_true(i) = policy_truth(x+1, B+1, m+1, M);
      
      % Q-learning: max_a Q(s,a) over feasible actions
      max_buy = min(floor(B/x), m_max - m);
      max_sell = min(m, floor((B_max - B)/x));
      acts = (-max_sell):max_buy;
      best_q = -inf;
      best_a = 0;
      for ai = 1:length(acts)
          qv = V_check(x+1, B+1, m+1, M, acts(ai) + a_offset);
          if qv > best_q
              best_q = qv;
              best_a = acts(ai);
          end
      end
      V(i) = best_q;
      a(i) = best_a;
  end

  value_errors = V - V_true;
  action_agree = sum(a == a_true);

  fprintf('\n=== Comparison over %d random states ===\n', num_samples);
  fprintf('  V* mean:        %.4f\n', mean(V_true));
  fprintf('  Model mean:   %.4f\n', mean(V));
  fprintf('  RMSE:           %.4f\n', sqrt(mean(value_errors.^2)));
  fprintf('  Action agree:   %d/%d (%.1f%%)\n', action_agree, num_samples, 100*action_agree/num_samples);


  figure('Position', [50, 50, 1200, 400]);

  % Plot 1: V* vs V_QL scatter
  subplot(1, 3, 1);
  scatter(V_true, V, 30, 'b', 'filled', 'MarkerFaceAlpha', 0.6); hold on;
  mn = min([V_true; V]); mx = max([V_true; V]);
  plot([mn mx], [mn mx], 'r--', 'LineWidth', 2);
  xlabel('V* (DP)'); ylabel('max_a Q(s,a)');
  title('Value Comparison');
  legend('States', 'Perfect match', 'Location', 'best');
  grid on; axis equal;

  % Plot 2: Error distribution
  subplot(1, 3, 2);
  histogram(value_errors, 20, 'FaceColor', [0.3 0.5 0.8]);
  xline(0, 'r--', 'LineWidth', 2);
  xlabel('V_{QL} - V*'); ylabel('Count');
  title(sprintf('Value Error Distribution (RMSE=%.2f)', sqrt(mean(value_errors.^2))));
  grid on;

  % Plot 3: Error vs V*
  subplot(1, 3, 3);
  scatter(V_true, value_errors, 30, 'b', 'filled', 'MarkerFaceAlpha', 0.6); hold on;
  yline(0, 'r--', 'LineWidth', 2);
  xlabel('V* (DP)'); ylabel('V_{QL} - V*');
  title('Error vs True Value');
  grid on;

  sgtitle('Q-Learning vs DP: Value Comparison across Random States');
  saveas(gcf, plot_file);
  fprintf('\nFigure saved.\n');
end