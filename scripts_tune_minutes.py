"""Walk-forward validation and tuning of the minutes model.

Minutes dominate every other source of error in FPL projection, so this is
the model that most deserves calibration rather than hand-tuning. For each
held-out gameweek we forecast P(60+) using only data available beforehand,
then score it with log loss and a reliability curve.
"""
import sys, itertools, time; sys.path.insert(0,'src')
import numpy as np, pandas as pd
from fpl.data.store import query
from fpl.models import minutes as M

hist = query("SELECT season,gw,code,et,minutes FROM player_gw "
             "WHERE season>='2023-24' AND et IS NOT NULL AND code IS NOT NULL")
hist = hist.dropna(subset=['code'])
TEST_SEASON, STEP = '2025-26', 3
test_gws = list(range(4, 39, STEP))

def evaluate(season_decay, halflife, prior_strength):
    M.PRIOR_STRENGTH = prior_strength
    ps, ys = [], []
    for gw in test_gws:
        past = hist[(hist['season'] < TEST_SEASON) |
                    ((hist['season'] == TEST_SEASON) & (hist['gw'] < gw))]
        if past.empty: continue
        base = M.history_base(past, current_season=TEST_SEASON,
                              halflife_gw=halflife, season_decay=season_decay)
        actual = hist[(hist['season']==TEST_SEASON) & (hist['gw']==gw)][['code','minutes']]
        m = actual.merge(base[['code','long']], on='code', how='inner')
        if m.empty: continue
        ps.append(m['long'].to_numpy()); ys.append((m['minutes']>=60).to_numpy().astype(float))
    p = np.clip(np.concatenate(ps), 1e-6, 1-1e-6); y = np.concatenate(ys)
    ll = -np.mean(y*np.log(p) + (1-y)*np.log(1-p))
    brier = np.mean((p-y)**2)
    return ll, brier, p, y

t0=time.time(); rows=[]
for sd, hl, pstr in itertools.product([0.05,0.10,0.20],[2.0,3.0,4.0,5.0],[0.25,0.5,1.0]):
    ll,br,_,_ = evaluate(sd,hl,pstr)
    rows.append((sd,hl,pstr,ll,br))
    print(f"season_decay={sd:<5} halflife={hl:<4} prior={pstr:<4} logloss={ll:.4f} brier={br:.4f} ({time.time()-t0:.0f}s)", flush=True)

df=pd.DataFrame(rows,columns=['season_decay','halflife','prior','logloss','brier'])
best=df.loc[df['logloss'].idxmin()]
print("\nBEST:", best.to_dict())
df.to_csv('data/minutes_tuning.csv',index=False)

ll,br,p,y = evaluate(best['season_decay'],best['halflife'],best['prior'])
print(f"\n=== reliability curve (best config) ===")
print(f"{'predicted':>12} {'actual':>8} {'n':>6}")
for lo,hi in [(0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,1.01)]:
    m=(p>=lo)&(p<hi)
    if m.sum(): print(f"{lo:.1f}-{hi:.1f}      {p[m].mean():>8.3f} {y[m].mean():>8.3f} {m.sum():>6}")
# baseline: predict the base rate for everyone
base_rate = y.mean()
bl = -np.mean(y*np.log(base_rate)+(1-y)*np.log(1-base_rate))
print(f"\nbaseline (always predict {base_rate:.3f}) logloss = {bl:.4f}")
print(f"model improvement: {100*(1-ll/bl):.1f}%")
