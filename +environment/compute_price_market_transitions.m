%{
    returns price_trans which
    is a num_prices times num_markets cell. Each corresponds is a struct
    where x_next, M_next, and prob are all arrays. for a given cell [x,M] ,
    x_next[j], M_next[j] and prob[j] basically equal to 
    P( x_next[j], M_next[j] | x, M) = prob[j]
%}

function [price_trans] = compute_price_market_transitions()
[x_bar, ~, ~, ~] = environment.constraint_params();
[p_market, p_noise, omega_vals] = environment.market_transition();

num_prices = x_bar + 1;
num_markets = 3;
price_trans = cell(num_prices, num_markets);

for x = 0:x_bar
    for M = 1:num_markets
        x_next_list = [];
        M_next_list = [];
        prob_list = [];
        
        for M_next = 1:num_markets
            pm = p_market(M, M_next);
            if pm == 0, continue; end
            
            for oi = 1:length(omega_vals)
                omega = omega_vals(oi);
                po = p_noise(M, oi);
                p_joint = pm * po;
                
                if x == 0
                    if omega >= x_bar, x_next = x_bar;
                    else, x_next = 0; end
                elseif x + omega >= x_bar, x_next = x_bar;
                elseif x + omega >= 0, x_next = x + omega;
                else, x_next = 0;
                end
                
                found = false;
                for j = 1:length(x_next_list)
                    if x_next_list(j) == x_next && M_next_list(j) == M_next
                        prob_list(j) = prob_list(j) + p_joint;
                        found = true;
                        break;
                    end
                end
                if ~found
                    x_next_list(end+1) = x_next;
                    M_next_list(end+1) = M_next;
                    prob_list(end+1) = p_joint;
                end
            end
        end
        
        price_trans{x+1, M}.x_next = x_next_list;
        price_trans{x+1, M}.M_next = M_next_list;
        price_trans{x+1, M}.prob = prob_list;
    end
end
end