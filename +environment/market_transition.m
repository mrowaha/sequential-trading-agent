function [p_market, p_noise, omega_vals] = market_transition()
% market transition matrix (rows: Bear, Sideways, Bull)
p_market = [
    0.5, 0.5, 0.0;
    0.2, 0.5, 0.3;
    0.0, 0.4, 0.6];

% noise values and distributions per market state
omega_vals = [-10, -5, -1, 1, 5, 10];
p_noise = [
    0.1, 0.2, 0.4, 0.2, 0.1, 0.0;   % Bear
    0.0, 0.1, 0.4, 0.4, 0.1, 0.0;   % Sideways
    0.0, 0.1, 0.2, 0.4, 0.2, 0.1];  % Bull
end