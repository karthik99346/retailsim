import numpy as np
import pandas as pd

def run_simulation(
    mean_demand: float,
    std_demand: float,
    order_quantity: float,
    selling_price: float,
    cost_price: float,
    holding_cost_per_unit: float = 0.5,
    stockout_penalty_per_unit: float = 2.0,
    n_simulations: int = 10000,
    seed: int = 42
) -> dict:
    """
    Run Monte Carlo simulation for retail demand uncertainty.
    Returns a dictionary of results and raw simulation data.
    """
    np.random.seed(seed)

    # Generate random demand scenarios
    simulated_demand = np.random.normal(mean_demand, std_demand, n_simulations)
    simulated_demand = np.maximum(simulated_demand, 0)  # demand can't be negative

    # Units sold = min(demand, order_qty)
    units_sold = np.minimum(simulated_demand, order_quantity)

    # Revenue and cost
    revenue = units_sold * selling_price
    total_cost = order_quantity * cost_price

    # Leftover stock (excess inventory)
    leftover = np.maximum(order_quantity - simulated_demand, 0)
    holding_cost = leftover * holding_cost_per_unit

    # Stockout units (lost sales)
    stockout_units = np.maximum(simulated_demand - order_quantity, 0)
    stockout_cost = stockout_units * stockout_penalty_per_unit

    # Profit per scenario
    profit = revenue - total_cost - holding_cost - stockout_cost

    # Aggregate results
    results = {
        # Raw arrays
        "profit_distribution": profit,
        "demand_distribution": simulated_demand,
        "units_sold_distribution": units_sold,
        "leftover_distribution": leftover,
        "stockout_distribution": stockout_units,

        # Summary stats
        "expected_profit": float(np.mean(profit)),
        "profit_std": float(np.std(profit)),
        "profit_5th": float(np.percentile(profit, 5)),
        "profit_95th": float(np.percentile(profit, 95)),
        "median_profit": float(np.median(profit)),

        # Probabilities
        "prob_loss": float(np.mean(profit < 0) * 100),
        "prob_profit": float(np.mean(profit >= 0) * 100),
        "prob_stockout": float(np.mean(simulated_demand > order_quantity) * 100),
        "prob_excess": float(np.mean(simulated_demand < order_quantity) * 100),

        # Demand stats
        "expected_demand": float(np.mean(simulated_demand)),
        "avg_units_sold": float(np.mean(units_sold)),
        "avg_leftover": float(np.mean(leftover)),
        "avg_stockout": float(np.mean(stockout_units)),

        # Break-even
        "break_even_demand": total_cost / selling_price if selling_price > 0 else 0,

        # Inputs echoed
        "n_simulations": n_simulations,
        "order_quantity": order_quantity,
        "total_investment": float(order_quantity * cost_price),
        "max_possible_revenue": float(order_quantity * selling_price),
        "max_possible_profit": float(order_quantity * (selling_price - cost_price)),
    }

    return results


def compute_params_from_csv(df: pd.DataFrame, sales_col: str) -> tuple:
    """Extract mean and std from a user-uploaded CSV sales column."""
    series = pd.to_numeric(df[sales_col], errors="coerce").dropna()
    return float(series.mean()), float(series.std())


def optimal_order_quantity(
    mean_demand: float,
    std_demand: float,
    selling_price: float,
    cost_price: float,
    holding_cost: float = 0.5,
    stockout_penalty: float = 2.0,
    n_simulations: int = 10000
) -> dict:
    """Find optimal order quantity by sweeping a range."""
    low  = max(1.0, mean_demand - 3 * max(std_demand, 1))
    high = mean_demand + 3 * max(std_demand, 1)
    step = max(1.0, (high - low) / 50)
    candidates = np.arange(low, high + step, step)
    if len(candidates) == 0:
        candidates = np.array([mean_demand])

    best_qty = mean_demand
    best_profit = -np.inf
    profits = []

    for qty in candidates:
        r = run_simulation(mean_demand, std_demand, qty, selling_price,
                           cost_price, holding_cost, stockout_penalty, n_simulations)
        profits.append(r["expected_profit"])
        if r["expected_profit"] > best_profit:
            best_profit = r["expected_profit"]
            best_qty = qty

    return {
        "optimal_qty": round(best_qty),
        "optimal_expected_profit": best_profit,
        "candidates": candidates.tolist(),
        "profits": profits
    }
