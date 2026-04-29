function [] = simulate_and_compare(V, policy, plots_file)
    [~, ~, ~, gamma] = environment.constraint_params();
    B0 = 30; % initial budget
    m0 = 0; % initial holdings
    x0 = 5; % initial price
    M0 = 2; % initial market state: 1=Bear, 2=Sideways, 3=Bull
    
    % simulation settings
    num_trials = 1000;
    T = 500;
    
    rng(42); % for reproducibility
    
    fprintf('Simulating Optimal Policy\n');
    fprintf('  %d trials, T=%d steps each\n', num_trials, T);
    
    disc_returns = zeros(num_trials, 1); % discounted cumulative reward
    total_returns = zeros(num_trials, 1); % undiscounted cumulative reward
    final_wealth = zeros(num_trials, 1);
    bankrupt_flag = zeros(num_trials, 1); % 1 if wealth ever hits 0
    
    tic;
    for trial = 1:num_trials
        x = x0;
        B = B0;
        m = m0;
        M = M0;
        
        W = B + m * x;
        
        disc_ret = 0;
        total_ret = 0;
        
        for k = 1:T
            a = policy(x+1, B+1, m+1, M);
            
            % apply action (deterministic update)
            B_next = B - a * x;
            m_next = m + a;
            % evolve price and market (stochastic)
            [x_next, M_next] = environment.market_price_step(x, M);
            % compute reward
            reward = m_next * (x_next - x);
            
            % accumulate returns
            disc_ret = disc_ret + gamma^(k-1) * reward;
            total_ret = total_ret + reward;
            
            % update state
            x = x_next;
            B = B_next;
            m = m_next;
            M = M_next;
            
            W = B + m * x;
            
            % check bankruptcy
            if W == 0
                bankrupt_flag(trial) = 1;
            end
        end
        
        disc_returns(trial) = disc_ret;
        total_returns(trial) = total_ret;
        final_wealth(trial) = W;
    end
    sim_time = toc;
    fprintf('  Simulation time: %.2f seconds\n', sim_time);
    
    %% ========== Task 3.2.1: Experimental vs Expected Performance ==========
    fprintf('\n=== Task 3.2.1: Experimental vs Expected Performance ===\n');
    
    V_star_s0 = V(x0+1, B0+1, m0+1, M0);
    
    fprintf('\nDiscounted return:\n');
    fprintf('  V*(s0) from DP   = %.4f\n', V_star_s0);
    fprintf('  Empirical mean   = %.4f\n', mean(disc_returns));
    fprintf('  Min / Max        = %.4f / %.4f\n', min(disc_returns), max(disc_returns));
    
    fprintf('\nFinal wealth (after T=%d steps):\n', T);
    fprintf('  Initial W0 = %d\n', B0 + m0 * x0);
    fprintf('  Mean       = %.2f\n', mean(final_wealth));
    fprintf('  Min / Max  = %.0f / %.0f\n', min(final_wealth), max(final_wealth));
    
    num_bankrupt = sum(bankrupt_flag);
    fprintf('Bankruptcy rate: %d / %d = %.1f%%\n', ...
        num_bankrupt, num_trials, 100 * num_bankrupt / num_trials);
    
    % Plot 1: Histogram of discounted returns vs V*(s0)
    subplot(1, 2, 1);
    histogram(disc_returns, 30, 'FaceColor', [0.3 0.5 0.8]);
    hold on;
    xline(V_star_s0, 'r--', 'LineWidth', 2);
    xline(mean(disc_returns), 'g--', 'LineWidth', 2);
    xlabel('Discounted Return');
    ylabel('Count');
    title('Distribution of Discounted Returns');
    legend('Empirical', sprintf('V*(s_0) = %.2f', V_star_s0), ...
        sprintf('Emp. Mean = %.2f', mean(disc_returns)));
    
    % Plot 2: Histogram of final wealth
    subplot(1, 2, 2);
    histogram(final_wealth, 30, 'FaceColor', [0.3 0.7 0.4]);
    hold on;
    xline(B0 + m0 * x0, 'r--', 'LineWidth', 2);
    xlabel('Final Wealth');
    ylabel('Count');
    title('Distribution of Final Wealth');
    legend('Empirical', sprintf('W_0 = %d', B0 + m0 * x0));
    sgtitle('Task 3.2: Experimental Performance of Optimal Policy (DP)');
    saveas(gcf, plots_file);
end