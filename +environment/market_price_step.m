function [x_next, M_next] = market_price_step(x, M)
    [x_bar, ~, ~, ~] = environment.constraint_params();
    [p_market, p_noise, omega_vals] = environment.market_transition();

    % sample next market state
    cum_prob = cumsum(p_market(M, :));
    M_next = find(rand() <= cum_prob, 1, 'first');
    
    % sample noise from current market state
    cum_omega = cumsum(p_noise(M, :));
    omega = omega_vals(find(rand() <= cum_omega, 1, 'first'));
    
    % price evolution
    if x == 0
        if omega >= x_bar, x_next = x_bar;
        else, x_next = 0; end
    elseif x + omega >= x_bar, x_next = x_bar;
    elseif x + omega >= 0, x_next = x + omega;
    else, x_next = 0;
    end
end