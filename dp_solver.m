classdef dp_solver
    methods (Static)
        function [V, policy] = value_iteration(price_trans)
            [x_bar, B_max, m_max, gamma] = environment.constraint_params();
            num_prices = x_bar + 1;
            num_budgets = B_max + 1;
            num_holdings = m_max + 1;
            num_markets = 3;
            
            V = zeros(num_prices, num_budgets, num_holdings, num_markets);
            policy = zeros(num_prices, num_budgets, num_holdings, num_markets);
            tol = 1e-6;
            max_iter = 5000;
            
            for iter = 1:max_iter
                V_old = V;
                for x = 0:x_bar
                    for B = 0:B_max
                        for m = 0:m_max
                            for M = 1:num_markets
                                if x == 0
                                    V(1, B+1, m+1, M) = 0;
                                    policy(1, B+1, m+1, M) = 0;
                                    continue;
                                end
                                max_buy = min(floor(B/x), m_max - m);
                                max_sell = min(m, floor((B_max - B)/x));
                                actions = (-max_sell):max_buy;
                                pt = price_trans{x+1, M};
                                best_val = -inf;
                                best_a = 0;
                                for ai = 1:length(actions)
                                    a = actions(ai);
                                    B_next = B - a * x;
                                    m_next = m + a;
                                    expected_val = 0;
                                    for j = 1:length(pt.prob)
                                        xn = pt.x_next(j);
                                        Mn = pt.M_next(j);
                                        p = pt.prob(j);
                                        reward = m_next * (xn - x);
                                        expected_val = expected_val + ...
                                            p * (reward + gamma * V_old(xn+1, B_next+1, m_next+1, Mn));
                                    end
                                    if expected_val > best_val
                                        best_val = expected_val;
                                        best_a = a;
                                    end
                                end
                                V(x+1, B+1, m+1, M) = best_val;
                                policy(x+1, B+1, m+1, M) = best_a;
                            end
                        end
                    end
                end
                delta = max(abs(V(:) - V_old(:)));
                if mod(iter, 100) == 0 || delta < tol
                    fprintf('  iteration %4d: max|dV| = %.8f\n', iter, delta);
                end
                if delta < tol
                    fprintf('  Value Iteration converged at iteration %d\n', iter);
                    break;
                end
            end
        end

        function [V, policy] = policy_iteration(price_trans)
            [x_bar, B_max, m_max, gamma] = environment.constraint_params();
            num_prices = x_bar + 1;
            num_budgets = B_max + 1;
            num_holdings = m_max + 1;
            num_markets = 3;
            
            V = zeros(num_prices, num_budgets, num_holdings, num_markets);
            policy = zeros(num_prices, num_budgets, num_holdings, num_markets);

            max_pi_iter = 100;
            pe_tol = 1e-8;
            pe_max_iter = 500;
            
            for pi_iter = 1:max_pi_iter
                
                for pe_iter = 1:pe_max_iter
                    V_old = V;
                    
                    for x = 0:x_bar
                        for B = 0:B_max
                            for m = 0:m_max
                                for M = 1:num_markets
                                    
                                    if x == 0
                                        V(1, B+1, m+1, M) = 0;
                                        continue;
                                    end
                                    
                                    a = policy(x+1, B+1, m+1, M);
                                    B_next = B - a * x;
                                    m_next = m + a;
                                    
                                    pt = price_trans{x+1, M};
                                    val = 0;
                                    for j = 1:length(pt.prob)
                                        xn = pt.x_next(j);
                                        Mn = pt.M_next(j);
                                        p = pt.prob(j);
                                        reward = m_next * (xn - x);
                                        val = val + p * (reward + gamma * V_old(xn+1, B_next+1, m_next+1, Mn));
                                    end
                                    V(x+1, B+1, m+1, M) = val;
                                end
                            end
                        end
                    end
                    
                    pe_delta = max(abs(V(:) - V_old(:)));
                    if pe_delta < pe_tol
                        break;
                    end
                end
                
                policy_stable = true;
                
                for x = 0:x_bar
                    for B = 0:B_max
                        for m = 0:m_max
                            for M = 1:num_markets
                                
                                if x == 0
                                    policy(1, B+1, m+1, M) = 0;
                                    continue;
                                end
                                
                                max_buy = min(floor(B / x), m_max - m);
                                max_sell = min(m, floor((B_max - B) / x));
                                actions = (-max_sell):max_buy;
                                
                                pt = price_trans{x+1, M};
                                best_val = -inf;
                                best_a = 0;
                                
                                for ai = 1:length(actions)
                                    a = actions(ai);
                                    B_next = B - a * x;
                                    m_next = m + a;
                                    
                                    expected_val = 0;
                                    for j = 1:length(pt.prob)
                                        xn = pt.x_next(j);
                                        Mn = pt.M_next(j);
                                        p = pt.prob(j);
                                        reward = m_next * (xn - x);
                                        expected_val = expected_val + ...
                                            p * (reward + gamma * V(xn+1, B_next+1, m_next+1, Mn));
                                    end
                                    
                                    if expected_val > best_val
                                        best_val = expected_val;
                                        best_a = a;
                                    end
                                end
                                
                                old_a = policy(x+1, B+1, m+1, M);
                                if best_a ~= old_a
                                    policy_stable = false;
                                end
                                policy(x+1, B+1, m+1, M) = best_a;
                            end
                        end
                    end
                end
                
                fprintf('  iteration %d: PE converged in %d iters (delta=%.2e), policy_stable=%d\n', ...
                    pi_iter, pe_iter, pe_delta, policy_stable);
                
                if policy_stable
                    fprintf('  Policy Iteration converged at iteration %d\n', pi_iter);
                    break;
                end
            end
        end
    end
end