import sys, json, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CWD = os.getcwd()
import numpy as np
FOCAL = [0, 3, 9, 14, 17, 26, 33, 44]          # mix of categories and strategy types
COMMIT = [0, 3, 1]                              # PID, online-LP, IQL
MULTS = [0.5, 0.75, 1.0, 1.25, 1.5]             # constant multiplier = m x target CPA
def job_list(episodes):
    J = []
    for e in episodes:
        # 'signal' lists the agents WITH the impression-level audience signal; the rest see only tick averages
        J += [(e, 'std', list(range(48))), (e, 'fp_std', list(range(48))), (e, 'nosig', [])]
        J += [(e, f'pilot_{j}', [j]) for j in FOCAL]
        J += [(e, f'hold_{j}', [i for i in range(48) if i != j]) for j in FOCAL]
        rng = np.random.default_rng(7)
        for q in (12, 24, 36):
            J.append((e, f'share_{q}', sorted(rng.choice(48, q, replace=False).tolist())))
        J += [(e, f'commit_{j}_{m}', [j, m]) for j in COMMIT for m in MULTS]
    return J
if __name__ == '__main__':
    import sim
    eps = [int(x) for x in sys.argv[1].split(',')]; out = os.path.join(CWD, sys.argv[2])
    done = set()
    if os.path.exists(out):
        done = {(d['e'], d['name']) for d in map(json.loads, open(out))}
    ags = sim.make_agents()
    with open(out, 'a') as f:
        for e, name, arg in job_list(eps):
            if (e, name) in done: continue
            t = time.time()
            if name.startswith('commit'):
                j, m = arg; r = sim.run_episode(e, fixed_alpha={j: m * sim.CPA[j]}, agents=ags); inf = []
            else:
                inf = arg; r = sim.run_episode(e, coarse=[i for i in range(48) if i not in inf],
                                               first_price=name.startswith('fp'), agents=ags)
            f.write(json.dumps(dict(e=e, name=name, informed=inf, secs=round(time.time() - t, 1),
                                    **{k: v.tolist() for k, v in r.items()})) + '\n'); f.flush()
