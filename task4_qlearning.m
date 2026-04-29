clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
[x_bar, B_max, m_max, gamma] = environment.constraint_params();
B0 = 30;
m0 = 0;
x0 = 5;
M0 = 2;

num_prices = x_bar + 1;
num_budgets = B_max + 1;
num_holdings = m_max + 1;
num_markets = 3;

num_actions = 2 * m_max + 1;  % a in {-m_max,...,+m_max}, 21 actions
a_offset = m_max + 1; % a_idx = a + a_offset maps to 1..21

num_episodes = 1500000;
T_episode = 300;
epsilon0 = 1.0;
epsilon_min = 0.01;
epsilon_decay = 0.999998;

Q = zeros(num_prices, num_budgets, num_holdings, num_markets, num_actions);
fprintf('\n=== Task 4.1.1: Tabular Q-Learning ===\n');

rng(0); % for repeoduction
epsilon = epsilon0;
eval_interval = 20000;

tic;
for ep = 1:num_episodes
    % random initial state for maximum exploration coverage. the exploring-starts
    x = randi([1, x_bar]);
    B = randi([0, B_max]);
    m = randi([0, m_max]);
    M = randi([1, num_markets]);
    
    for k = 1:T_episode
        % feasible action set A(s)
        if x == 0
            actions = 0;
        else
            max_buy = min(floor(B / x), m_max - m);
            max_sell = min(m, floor((B_max - B) / x));
            actions = (-max_sell):max_buy;
        end
        num_feasible = length(actions);
        
        
        % epsilon-greedy policy
        best_val = -inf; a_greedy = actions(1);
        for ai = 1:num_feasible
            q_val = Q(x+1, B+1, m+1, M, actions(ai) + a_offset);
            if q_val > best_val
                best_val = q_val;
                a_greedy = actions(ai);
            end
        end
        
        if rand() < epsilon
            a = actions(randi(num_feasible));
        else
            a = a_greedy;
        end
        
        % apply action
        B_next = B - a * x;
        m_next = m + a;
        
        [x_next, M_next] = environment.market_price_step(x, M);
        reward = m_next * (x_next - x);
        
        %  max_{a'} Q(s', a')
        if x_next == 0
            max_Q_next = 0;
        else
            max_buy_n = min(floor(B_next / x_next), m_max - m_next);
            max_sell_n = min(m_next, floor((B_max - B_next) / x_next));
            actions_next = (-max_sell_n):max_buy_n;
            max_Q_next = -inf;
            for ai = 1:length(actions_next)
                q_val = Q(x_next+1, B_next+1, m_next+1, M_next, actions_next(ai) + a_offset);
                if q_val > max_Q_next
                    max_Q_next = q_val;
                end
            end
        end
        
        % Start with alpha for fast learning, decay toward 0.01
        % so Q-values can settle once the policy stabilizes.
        a_idx = a + a_offset;
        alpha = max(0.0075, 0.12 * (1 - ep / num_episodes));
        
        % Q-value update
        td_target = reward + gamma * max_Q_next;
        Q(x+1, B+1, m+1, M, a_idx) = Q(x+1, B+1, m+1, M, a_idx) + ...
            alpha * (td_target - Q(x+1, B+1, m+1, M, a_idx));
        
        % transition
        x = x_next; B = B_next; m = m_next; M = M_next;
        
        if x == 0 && m == 0
            break;
        end
    end
    
    epsilon = max(epsilon * epsilon_decay, epsilon_min);
    
    if mod(ep, eval_interval) == 0
        fprintf('  Ep %6d: eps=%.4f\n', ep,  epsilon );
    end
end
q_time = toc;
fprintf('Q-Learning time: %.2f seconds\n', q_time);

% build policy for Q-Learning by extracting greedy policy
policy_q = zeros(num_prices, num_budgets, num_holdings, num_markets);

for x = 0:x_bar
    for B = 0:B_max
        for m = 0:m_max
            for M = 1:num_markets
                if x == 0
                    policy_q(1, B+1, m+1, M) = 0;
                    continue;
                end
                max_buy = min(floor(B/x), m_max - m);
                max_sell = min(m, floor((B_max - B)/x));
                actions = (-max_sell):max_buy;
                best_val = -inf; best_a = 0;
                for ai = 1:length(actions)
                    q_val = Q(x+1, B+1, m+1, M, actions(ai) + a_offset);
                    if q_val > best_val
                        best_val = q_val;
                        best_a = actions(ai);
                    end
                end
                policy_q(x+1, B+1, m+1, M) = best_a;
            end
        end
    end
end

save(fullfile(script_dir, 'qlearning_results.mat'), 'Q', 'policy_q');
fprintf('\nResults saved.\n');
