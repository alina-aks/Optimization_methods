from __future__ import annotations

import numpy as np


DEFAULTS = dict(
    method="hybrid",       
    pop_size=40,          
    elite=2,              
    tournament_size=3,     
    crossover_prob=0.9,    
    mutation_prob=0.1,    
    mutation_sigma=0.1,    
    sbx_eta=15.0,          
    local_interval=10,     
    local_elites=2,        
    local_share=0.2,       
    local_budget=200,      
    nm_step=0.05,          
    nm_xtol=1e-8,          
    nm_ftol=1e-12,        
)


class Budget:
    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f = f
        self.max_nfe = max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints) if constraints is not None else []
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.fallback_x, self.fallback_f, self.fallback_score = None, np.inf, np.inf
        self.history, self.switches, self.snapshots, self.trajectory = [], [], [], []
        self.stage_nfe = {"ga": 0, "nm": 0}
        self.current_stage = "ga"
        self.local_calls = 0
        self.local_improvements = 0

    @property
    def left(self):
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(np.asarray(x, dtype=float), self.lo, self.hi)

    def eval(self, x):
        if self.left <= 0:
            return np.inf
        x = self.clip(x)
        fx = float(self.f(x))
        self.nfe += 1
        self.stage_nfe[self.current_stage] += 1

        violation = sum(max(0.0, float(g(x))) for g in self.constraints)
        score = fx + self.penalty * violation
        if self.fallback_x is None or score < self.fallback_score:
            self.fallback_x, self.fallback_f = x.copy(), fx
            self.fallback_score = score
        if violation == 0 and (self.best_x is None or fx < self.best_f):
            self.best_x, self.best_f = x.copy(), fx
            self.trajectory.append((self.nfe, x.copy()))
        self.history.append(self.best_f)
        return score

    def stage(self, name):
        self.current_stage = name
        label = "ГА" if name == "ga" else "Нелдер–Мид"
        self.switches.append((self.nfe, label))

    def snap(self, name, points):
        if len(self.snapshots) < 4:
            self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        feasible = self.best_x is not None
        x = self.best_x if feasible else self.fallback_x
        fx = self.best_f if feasible else self.fallback_f
        return dict(
            x=x.copy(), f=fx, nfe=self.nfe, history=self.history,
            switches=self.switches, snapshots=self.snapshots,
            trajectory=self.trajectory, stage_nfe=self.stage_nfe,
            local_calls=self.local_calls, local_improvements=self.local_improvements,
            feasible=feasible,
        )


def tournament(pop, values, rng, size):
    candidates = rng.integers(0, len(pop), size=size)
    winner = candidates[np.argmin(values[candidates])]
    return pop[winner].copy()


def sbx(parent1, parent2, rng, eta):
    u = rng.random(len(parent1))
    power = 1.0 / (eta + 1.0)
    beta = np.where(u <= 0.5, (2.0 * u) ** power,
                    (1.0 / (2.0 * (1.0 - u))) ** power)
    middle = (parent1 + parent2) / 2.0
    spread = beta * (parent1 - parent2) / 2.0
    return middle + spread, middle - spread


def nelder_mead(B, x0, f0, limit, p, save_start=False):
    stop = min(B.max_nfe, B.nfe + limit)
    best_x, best_value = B.clip(x0), float(f0)

    def evaluate(x):
        nonlocal best_x, best_value
        value = B.eval(x)
        if value < best_value:
            best_x, best_value = x.copy(), value
        return value

    simplex = [B.clip(x0)]
    values = [float(f0)]
    for j in range(2):
        if B.nfe >= stop:
            break
        point = simplex[0].copy()
        step = p["nm_step"] * (B.hi[j] - B.lo[j])
        point[j] += step if point[j] + step <= B.hi[j] else -step
        point = B.clip(point)
        simplex.append(point)
        values.append(evaluate(point))
    simplex, values = np.array(simplex), np.array(values)
    if save_start:
        B.snap("Начальный симплекс", simplex)

    if len(simplex) < 3:
        return best_x.copy(), best_value, simplex

    while B.nfe < stop:
        order = np.argsort(values)
        simplex, values = simplex[order], values[order]
        small_x = np.max(np.abs(simplex[1:] - simplex[0])) <= p["nm_xtol"]
        small_f = np.max(np.abs(values[1:] - values[0])) <= p["nm_ftol"]
        if small_x and small_f:
            break

        center = (simplex[0] + simplex[1]) / 2.0
        reflected = B.clip(center + (center - simplex[2]))
        fr = evaluate(reflected)

        if fr < values[0]:
            if B.nfe < stop:
                expanded = B.clip(center + 2.0 * (center - simplex[2]))
                fe = evaluate(expanded)
                if fe < fr:
                    simplex[2], values[2] = expanded, fe
                else:
                    simplex[2], values[2] = reflected, fr
            else:
                simplex[2], values[2] = reflected, fr
        elif fr < values[1]:
            simplex[2], values[2] = reflected, fr
        else:
            if B.nfe >= stop:
                break
            outside = fr < values[2]
            target = reflected if outside else simplex[2]
            contracted = B.clip(center + 0.5 * (target - center))
            fc = evaluate(contracted)
            accepted = fc <= fr if outside else fc < values[2]
            if accepted:
                simplex[2], values[2] = contracted, fc
            else:
                for j in (1, 2):
                    if B.nfe >= stop:
                        break
                    simplex[j] = B.clip(simplex[0] + 0.5 * (simplex[j] - simplex[0]))
                    values[j] = evaluate(simplex[j])

    return best_x.copy(), best_value, simplex


def genetic_algorithm(B, rng, p, hybrid):
    B.stage("ga")
    size = min(p["pop_size"], B.left)
    pop = rng.uniform(B.lo, B.hi, size=(size, 2))
    values = np.array([B.eval(x) for x in pop])
    B.snap("Начальная популяция", pop)
    elite = min(p["elite"], size - 1)
    local_limit = int(B.max_nfe * p["local_share"]) if hybrid else 0
    generation = 0
    first_local = True

    while B.left > 0:
        order = np.argsort(values)
        new_pop, new_values = pop[order].copy(), values[order].copy()
        position = elite
        while position < size and B.left > 0:
            parent1 = tournament(pop, values, rng, p["tournament_size"])
            parent2 = tournament(pop, values, rng, p["tournament_size"])
            if rng.random() < p["crossover_prob"]:
                children = sbx(parent1, parent2, rng, p["sbx_eta"])
            else:
                children = (parent1, parent2)
            for child in children:
                if position >= size or B.left <= 0:
                    break
                mask = rng.random(2) < p["mutation_prob"]
                child = child + mask * rng.normal(0.0, p["mutation_sigma"] * (B.hi - B.lo))
                child = B.clip(child)
                new_pop[position] = child
                new_values[position] = B.eval(child)
                position += 1
        pop, values = new_pop, new_values
        generation += 1

        local_left = local_limit - B.stage_nfe["nm"]
        if generation % p["local_interval"] == 0 and local_left > 0 and B.left > 0:
            if first_local:
                B.snap("Перед первым локальным этапом", pop)
            B.stage("nm")
            leaders = np.argsort(values)[:p["local_elites"]]
            for index in leaders:
                limit = min(p["local_budget"], local_limit - B.stage_nfe["nm"], B.left)
                if limit <= 0:
                    break
                B.local_calls += 1
                point, value, _ = nelder_mead(B, pop[index], values[index], limit, p)
                if value < values[index]:
                    pop[index], values[index] = point, value
                    B.local_improvements += 1
            if first_local:
                B.snap("После первого локального этапа", pop)
                first_local = False
            if B.left > 0:
                B.stage("ga")
    B.snap("Конечная популяция", pop)


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 2) or not np.all(np.isfinite(bounds)):
        raise ValueError("bounds должны содержать две пары конечных границ.")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Нижние границы должны быть меньше верхних.")
    if int(max_nfe) != max_nfe or max_nfe < 1:
        raise ValueError("max_nfe должен быть положительным целым числом.")
    if p["method"] not in ("hybrid", "ga", "nm"):
        raise ValueError("method: hybrid, ga или nm.")
    for name in ("pop_size", "elite", "tournament_size", "local_interval", "local_elites", "local_budget"):
        if int(p[name]) != p[name]:
            raise ValueError(f"{name} должен быть целым числом.")
        p[name] = int(p[name])
    if p["pop_size"] < 2 or not 0 <= p["elite"] < p["pop_size"]:
        raise ValueError("Нужны pop_size >= 2 и 0 <= elite < pop_size.")
    if min(p["tournament_size"], p["local_interval"], p["local_budget"]) < 1:
        raise ValueError("Размер турнира, интервал и локальный бюджет должны быть положительными.")
    if not 1 <= p["local_elites"] <= 3:
        raise ValueError("Локально уточняются от 1 до 3 особей.")
    for name in ("crossover_prob", "mutation_prob", "local_share"):
        if not 0 <= p[name] <= 1:
            raise ValueError(f"{name} должен лежать в [0, 1].")
    if p["sbx_eta"] < 0 or p["mutation_sigma"] < 0:
        raise ValueError("Параметр SBX и отклонение мутации должны быть неотрицательными.")
    if not 0 < p["nm_step"] <= 1 or min(p["nm_xtol"], p["nm_ftol"]) <= 0:
        raise ValueError("Нужны 0 < nm_step <= 1 и положительные допуски НМ.")

    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, int(max_nfe), constraints)
    if p["method"] == "nm":
        B.stage("nm")
        start = rng.uniform(B.lo, B.hi)
        start_value = B.eval(start)
        B.local_calls = 1
        _, value, simplex = nelder_mead(B, start, start_value, B.left, p, save_start=True)
        B.local_improvements = int(value < start_value)
        B.snap("Конечный симплекс", simplex)
    else:
        genetic_algorithm(B, rng, p, hybrid=p["method"] == "hybrid")
    return B.result()
