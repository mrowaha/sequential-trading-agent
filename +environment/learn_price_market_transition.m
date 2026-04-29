%{
    this script exposes a function that learns price market transitions
    with experience instead of computing them
%}

function [learned_price_trans] = learn_price_market_transition(num_sample_traj, T_sample, x0, M0)
    fprintf('learning price-market transitions from %d trajectories (T=%d)\n', num_sample_traj, T_sample);
  
    [x_bar, ~, ~, ~] = environment.constraint_params();
    num_prices = x_bar + 1;
    num_markets = 3;

    % step 1: count (x, M) -> (x', M') transitions
    % counts(x+1, M, x'+1, M') = number of times this transition was observed
    counts = zeros(num_prices, num_markets, num_prices, num_markets);
    
    for trial = 1:num_sample_traj
        x_curr = x0;
        M_curr = M0;
        for k = 1:T_sample
            [x_next, M_next] = environment.market_price_step(x_curr, M_curr);
            counts(x_curr+1, M_curr, x_next+1, M_next) = ...
                counts(x_curr+1, M_curr, x_next+1, M_next) + 1;
            x_curr = x_next;
            M_curr = M_next;
        end
    end
    
    %% step 2: normalize to get P(x', M' | x, M) ----
    learned_price_trans = cell(num_prices, num_markets);
    
    for x = 0:x_bar
        for M = 1:num_markets
            row_counts = squeeze(counts(x+1, M, :, :));  % (num_prices x num_markets)
            total = sum(row_counts(:));
            
            x_next_list = [];
            M_next_list = [];
            prob_list = [];
            
            if total > 0
                for xn = 0:x_bar
                    for Mn = 1:num_markets
                        c = row_counts(xn+1, Mn);
                        if c > 0
                            x_next_list(end+1) = xn;
                            M_next_list(end+1) = Mn;
                            prob_list(end+1) = c / total;
                        end
                    end
                end
            else
                % no data for this (x, M): use uniform meaning no data for
                % them so assume these equally likely
                for xn = 0:x_bar
                    for Mn = 1:num_markets
                        x_next_list(end+1) = xn;
                        M_next_list(end+1) = Mn;
                        prob_list(end+1) = 1 / (num_prices * num_markets);
                    end
                end
            end
            
            learned_price_trans{x+1, M}.x_next = x_next_list;
            learned_price_trans{x+1, M}.M_next = M_next_list;
            learned_price_trans{x+1, M}.prob = prob_list;
        end
    end
end