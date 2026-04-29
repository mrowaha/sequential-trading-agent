clear; clc; close all;


x_bar = 20; % price cap
B0 = 30; % initial budget
m0 = 0; % initial holdings
x0 = 5; % initial price
M0 = 2; % initial market state: 1=Bear, 2=Sideways, 3=Bull
B_max = 50; % max budget
m_max = 10; % max holdings

num_trials = 200;
T = 100000; % time horizon per trial

% market transition matrix (rows: Bear, Sideways, Bull)
p_market = [
    0.5, 0.5, 0.0;
    0.2, 0.5, 0.3;
    0.0, 0.4, 0.6];
% Noise values
omega_vals = [-10, -5, -1, 1, 5, 10];

% ///////// noise distributions per market state ////////
% each row corresponds to noise distribution in each market

% original noise distribution is as per given in the assignment
% this has slow mixing of the Markov chains
p_noise_original = [
    0.1, 0.2, 0.4, 0.2, 0.1, 0.0;   % Bear
    0.0, 0.1, 0.4, 0.4, 0.1, 0.0;   % Sideways
    0.0, 0.1, 0.2, 0.4, 0.2, 0.1];  % Bull


% this modified distribution can be used for faster mixing when x_bar <= 10
p_noise_balanced = [
    0.10, 0.20, 0.10, 0.20, 0.20, 0.20;
    0.05, 0.10, 0.15, 0.30, 0.25, 0.15;
    0.02, 0.05, 0.08, 0.25, 0.30, 0.30];


p_noise = p_noise_original;
% p_noise = p_noise_balanced;
% ////////////////////////////////////////

% /////////// generating trajectories for task 2.2 /////////
price_all = zeros(num_trials, T+1);
market_all = zeros(num_trials, T+1);

rng(0);
for trial = 1:num_trials
    x_curr = x0;
    m_curr = M0;
    price_all(trial, 1) = x_curr;
    market_all(trial, 1) = m_curr;
    
    for k = 1:T
        [x_next, m_next] = environment.market_price_step(x_curr, m_curr, p_market, omega_vals, p_noise, x_bar);
        price_all(trial, k+1) = x_next;
        market_all(trial, k+1) = m_next;
        x_curr = x_next; m_curr = m_next;
    end
end

% Empirical market state frequencies
emp_pi_B  = mean(market_all(:) == 1);
emp_pi_S  = mean(market_all(:) == 2);
emp_pi_Bu = mean(market_all(:) == 3);

% Empirical average price
emp_avg_price = mean(price_all(:));
% Empirical price distribution
emp_price_dist = histcounts(price_all(:), [-0.5, (0:x_bar)+0.5], 'Normalization', 'probability');

% /////// comparing the empirical results with analytical results /////////
fprintf('=== Task 2.3: Comparison between Analytical and Empirical ===\n');

% analytical market stationary distribution (from Task 1.1)
ana_pi_B  = 8/43;
ana_pi_S  = 20/43;
ana_pi_Bu = 15/43;

% analytical price stationary distribution (from Task 1.2)
num_prices = x_bar + 1;
num_markets = 3;
num_joint = num_prices * num_markets;
joint_idx = @(x, M) x * num_markets + M;

joint_dist = zeros(num_joint, num_joint);
for x = 0:x_bar
    for m = 1:num_markets
        row = joint_idx(x, m);
        for m_next = 1:num_markets
            p_m = p_market(m, m_next);
            if p_m == 0, continue; end
            for oi = 1:length(omega_vals)
                omega = omega_vals(oi);
                p_o = p_noise(m, oi);
                
                % Price transition: eq(1) from assignment
                % x=0 is absorbing when x_bar > max(omega_vals)
                if x == 0
                    if omega >= x_bar
                        x_next = x_bar;
                    else
                        x_next = 0;
                    end
                elseif x + omega >= x_bar
                    x_next = x_bar;
                elseif x + omega >= 0
                    x_next = x + omega;
                else
                    x_next = 0;
                end
                
                col = joint_idx(x_next, m_next);
                joint_dist(row, col) = joint_dist(row, col) + p_m * p_o;
            end
        end
    end
end

% stationary distribution via power iteration
mu_joint = ones(num_joint, 1) / num_joint;
for iter = 1:10000
    mu_new = joint_dist' * mu_joint;
    mu_new = mu_new / sum(mu_new);
    if max(abs(mu_new - mu_joint)) < 1e-12
        break;
    end
    mu_joint = mu_new;
end
mu_joint = mu_joint / sum(mu_joint);

% marginal price distribution
ana_price_dist = zeros(1, num_prices);
for x = 0:x_bar
    for m = 1:num_markets
        ana_price_dist(x+1) = ana_price_dist(x+1) + mu_joint(joint_idx(x, m));
    end
end
ana_avg_price = sum((0:x_bar) .* ana_price_dist);

fprintf('\nMarket Stationary Distribution:\n');
fprintf('  %-12s %-12s %-12s\n', 'State', 'Analytical', 'Empirical');
fprintf('  %-12s %-12.4f %-12.4f\n', 'Bear', ana_pi_B, emp_pi_B);
fprintf('  %-12s %-12.4f %-12.4f\n', 'Sideways', ana_pi_S, emp_pi_S);
fprintf('  %-12s %-12.4f %-12.4f\n', 'Bull', ana_pi_Bu, emp_pi_Bu);

fprintf('\nPrice Stationary Distribution:\n');
fprintf('  %-8s %-12s %-12s\n', 'Price', 'Analytical', 'Empirical');
for xi = 0:x_bar
    fprintf('  %-8d %-12.4f %-12.4f\n', xi, ana_price_dist(xi+1), emp_price_dist(xi+1));
end

fprintf('\nAverage Price:\n');
fprintf('  Analytical: %.4f\n', ana_avg_price);
fprintf('  Empirical:  %.4f\n', emp_avg_price);
