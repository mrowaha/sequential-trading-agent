clear; clc; close all;

[x_bar, B_max, m_max, gamma] = environment.constraint_params();
B0 = 30;
m0 = 0;
x0 = 5;
M0 = 2;

num_prices = x_bar + 1;
num_budgets = B_max + 1;
num_holdings = m_max + 1;
num_markets = 3;

num_actions = 2 * m_max + 1;
a_offset = m_max + 1;

num_episodes = 500000;
T_episode = 300;

% Learning rate schedule
alpha0 = 0.05;
alpha_min = 0.005;

% temperature schedule (softmax analog of epsilon decay)
tau0 = 2.0;
tau_min = 0.5;

h = zeros(num_prices, num_budgets, num_holdings, num_markets, num_actions);

script_dir = fileparts(mfilename('fullpath'));
fprintf('\n=== Task 4.1.2: Monte Carlo Policy Gradient (REINFORCE) ===\n');

rng(0);
eval_interval = 10000;
eval_returns = [];
eval_episodes = [];

tic;
for ep = 1:num_episodes
    
    progress = ep / num_episodes;
    alpha = alpha0 + (alpha_min - alpha0) * progress;
    tau   = tau0   + (tau_min   - tau0)   * progress;
    
    % generate episodes following pi(theta)
    x = randi([1, x_bar]);
    B = randi([0, B_max]);
    m = randi([0, m_max]);
    M = randi([1, num_markets]);
    
    states_x = zeros(T_episode, 1);
    states_B = zeros(T_episode, 1);
    states_m = zeros(T_episode, 1);
    states_M = zeros(T_episode, 1);
    actions  = zeros(T_episode, 1);
    rewards  = zeros(T_episode, 1);
    feas_actions_cell = cell(T_episode, 1);
    feas_probs_cell   = cell(T_episode, 1);
    ep_len = 0;
    
    for k = 1:T_episode
        ep_len = ep_len + 1;
        states_x(k) = x;
        states_B(k) = B;
        states_m(k) = m;
        states_M(k) = M;
        
        if x == 0
            feas = 0;
        else
            max_buy  = min(floor(B / x), m_max - m);
            max_sell = min(m, floor((B_max - B) / x));
            feas = (-max_sell):max_buy;
        end
        num_feas = length(feas);
        feas_actions_cell{k} = feas;
        
        % softmax with temperature
        logits = zeros(num_feas, 1);
        for ai = 1:num_feas
            logits(ai) = h(x+1, B+1, m+1, M, feas(ai) + a_offset);
        end
        logits = logits / tau;
        logits = logits - max(logits);
        exp_logits = exp(logits);
        probs = exp_logits / sum(exp_logits);
        feas_probs_cell{k} = probs;
        
        % sample action
        cum_p = cumsum(probs);
        idx = find(rand() <= cum_p, 1, 'first');
        a = feas(idx);
        actions(k) = a;
        
        % apply action
        B_next = B - a * x;
        m_next = m + a;
        
        % environment step
        [x_next, M_next] = environment.market_price_step(x, M);
        reward = m_next * (x_next - x);
        rewards(k) = reward;
        
        x = x_next; B = B_next; m = m_next; M = M_next;
        
        if x == 0 && m == 0
            break;
        end
    end
    
    % compute returns and update
    G = zeros(ep_len, 1);
    G(ep_len) = rewards(ep_len);
    for t = (ep_len-1):-1:1
        G(t) = rewards(t) + gamma * G(t+1);
    end
    
    for t = 1:ep_len
        qt = G(t);
        sx = states_x(t);
        sB = states_B(t);
        sm = states_m(t);
        sM = states_M(t);
        a_chosen = actions(t);
        feas = feas_actions_cell{t};
        probs = feas_probs_cell{t};
        num_feas = length(feas);
        
        for ai = 1:num_feas
            a_i = feas(ai);
            a_idx = a_i + a_offset;
            if a_i == a_chosen
                grad = (1 / tau) * (1 - probs(ai));
            else
                grad = (1 / tau) * (-probs(ai));
            end
            h(sx+1, sB+1, sm+1, sM, a_idx) = ...
                h(sx+1, sB+1, sm+1, sM, a_idx) + alpha * grad * qt;
        end
    end
    
    if mod(ep, eval_interval) == 0
        fprintf('  Ep %6d: alpha=%.4f, tau=%.3f\n', ep, alpha, tau);
    end
end
reinforce_time = toc;
fprintf('REINFORCE time: %.2f seconds\n', reinforce_time);

% extract greedy policy
policy_rf = zeros(num_prices, num_budgets, num_holdings, num_markets);

for x = 0:x_bar
    for B = 0:B_max
        for m = 0:m_max
            for M = 1:num_markets
                if x == 0
                    policy_rf(1, B+1, m+1, M) = 0;
                    continue;
                end
                max_buy  = min(floor(B/x), m_max - m);
                max_sell = min(m, floor((B_max - B)/x));
                feas = (-max_sell):max_buy;
                best_val = -inf; best_a = 0;
                for ai = 1:length(feas)
                    hv = h(x+1, B+1, m+1, M, feas(ai) + a_offset);
                    if hv > best_val
                        best_val = hv;
                        best_a = feas(ai);
                    end
                end
                policy_rf(x+1, B+1, m+1, M) = best_a;
            end
        end
    end
end

save(fullfile(script_dir, 'reinforce_results.mat'), 'h', 'policy_rf');
fprintf('\nResults saved.\n');