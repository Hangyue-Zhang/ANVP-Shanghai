import json
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize
from sklearn.model_selection import GridSearchCV, KFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [f"Topen_{side}_{month:02d}_C" for month in range(4, 12) for side in "LU"]
TARGETS = ["H_open_comfort_h", "I_total_load_kWh_m2"]
SEED = 20261018


def train(data):
    x = data[FEATURES].to_numpy(np.float32)
    train_rows = data.split.eq("train").to_numpy()
    order = data.sample_id.argsort().to_numpy()
    pairs = json.dumps([[i, i + 1] for i in range(0, 16, 2)])
    estimator = XGBRegressor(learning_rate=0.1, subsample=0.85, colsample_bytree=0.9,
                             reg_lambda=3, interaction_constraints=pairs, tree_method="hist",
                             random_state=SEED, n_jobs=1)
    grid = {"n_estimators": [1200, 2000], "max_depth": [2, 3]}
    cv = KFold(5, shuffle=True, random_state=SEED)
    models = []
    for target in TARGETS:
        y = data[target].to_numpy(float)
        search = GridSearchCV(estimator, grid, scoring="neg_root_mean_squared_error", cv=cv)
        search.fit(x[train_rows], y[train_rows])
        model = search.best_estimator_
        r2 = model.score(x[~train_rows], y[~train_rows])
        print(f"{target}  R2={r2:.4f}  {search.best_params_}", flush=True)
        models.append(model.fit(x[order], y[order]))
    return models


class MonthlyRepair(Repair):
    def _do(self, problem, x, **kwargs):
        x = np.clip(np.floor(x + 0.5), problem.xl, problem.xu).astype(int)
        return np.sort(x.reshape(-1, 8, 2), axis=2).reshape(-1, 16)


class Thresholds(Problem):
    def __init__(self, models):
        bounds = pd.read_csv(ROOT / "02_data/monthly_bounds.csv").set_index("month")
        lo, hi = np.rint(bounds.loc[4:11].to_numpy().T * 10).astype(int)
        super().__init__(n_var=16, n_obj=2, vtype=int, xl=lo.repeat(2), xu=hi.repeat(2))
        self.models, self.archive = models, []

    def _evaluate(self, x, out, **kwargs):
        h, load = (model.predict(x.astype(np.float32) / 10) for model in self.models)
        out["F"] = np.column_stack([-h, load]).astype(float)
        self.archive.append(np.column_stack([x / 10, h, load]))


def optimize(models):
    problem = Thresholds(models)
    for seed in (101, 202, 303, 404, 505):
        algorithm = NSGA2(pop_size=100, sampling=IntegerRandomSampling(), repair=MonthlyRepair(),
                          crossover=SBX(prob=0.9, eta=15), mutation=PM(prob=1, prob_var=1/16, eta=20))
        minimize(problem, algorithm, ("n_gen", 200), seed=seed)
    values = np.vstack(problem.archive)
    ranked = values[np.lexsort((values[:, -1], -values[:, -2]))]
    load = ranked[:, -1]
    return ranked[load < np.r_[np.inf, np.minimum.accumulate(load[:-1])]]


def topsis(front):
    benefit = front[:, -2:] * [1, -1]
    z = (benefit - benefit.min(0)) / np.maximum(np.ptp(benefit, axis=0), 1e-12)
    d_best = np.linalg.norm(z - z.max(0), axis=1)
    d_worst = np.linalg.norm(z - z.min(0), axis=1)
    score = d_worst / np.maximum(d_best + d_worst, 1e-12)
    balanced = np.lexsort((-front[:, -2], front[:, -1], -score))[0]
    columns = FEATURES + ["pred_" + t for t in TARGETS]
    selected = pd.DataFrame(front[[0, balanced, -1]], columns=columns)
    selected.insert(0, "sample_id", ["max_comfort", "balanced", "min_load"])
    return selected


if __name__ == "__main__":
    data = pd.read_csv(ROOT / "02_data/samples.csv", float_precision="round_trip")
    front = optimize(train(data))
    print(f"{len(front)} non-dominated solutions")
    candidates = topsis(front)
    (ROOT / "outputs").mkdir(exist_ok=True)
    candidates.to_csv(ROOT / "outputs/candidates.csv", index=False)
    print(candidates.iloc[:, [0, -2, -1]].to_string(index=False))
