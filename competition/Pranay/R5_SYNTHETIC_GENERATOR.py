#!/usr/bin/env python3
"""Auditable Round 5 HYBRID quantity-weighted customer-information PRICE+RFQ generator.

Requirements: Python 3.10+, numpy, pandas.
Generate eight sample sessions: python R5_SYNTHETIC_GENERATOR.py --sessions 8 --profile balanced
Generate the planned 1000: python R5_SYNTHETIC_GENERATOR.py --sessions 1000 --profile competition --output R5_1000
Create the 1000-session schedule without big output: python R5_SYNTHETIC_GENERATOR.py --sessions 1000 --profile competition --plan-only

Input files required in --input-dir: r5_data.csv, r5_rfqs.csv, r5_settlement_rules.csv.
Outputs per session: same three CSVs, plus manifest and validation summaries.
Only price and RFQ tapes are generated; hidden reservation limits, trade execution and PnL are handled by the separate RFQ backtester.
"""
import argparse
import ast
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

PRODUCTS = [f'P{k:03d}' for k in range(1,301)]
BASE = PRODUCTS[:50]
SCENARIOS = (
    'gaussian_calibrated',
    'stationary_bootstrap',
    'informedness_weak',
    'informedness_reversed',
    'role_ratio_reversed',
    'volatility_spike',
    'crash_correlation',
    'conditional_gan_customers',
)
# Designed stress-test allocation, not an estimate of official hidden-market frequencies.
COMPETITION_COUNTS = {
    'gaussian_calibrated': 225,
    'stationary_bootstrap': 135,
    'informedness_weak': 135,
    'informedness_reversed': 135,
    'role_ratio_reversed': 90,
    'volatility_spike': 90,
    'crash_correlation': 90,
    'conditional_gan_customers': 100,
}



def parse_rule(src):
    if src == 'LAST_PRICE': return None
    node = ast.parse(src, mode='eval').body
    allowed = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.BinOp, ast.UnaryOp,
               ast.Call, ast.Add, ast.Sub, ast.Mult, ast.USub, ast.UAdd)
    for x in ast.walk(node):
        if not isinstance(x, allowed): raise ValueError('Unsafe rule node: '+repr(x))
        if isinstance(x, ast.Name) and x.id not in PRODUCTS and x.id != 'rand':
            raise ValueError('Unrecognized rule identifier: '+x.id)
        if isinstance(x, ast.Call) and (not isinstance(x.func, ast.Name) or x.func.id != 'rand'
                                        or len(x.args)!=2 or x.keywords):
            raise ValueError('Unexpected rule call: '+src)
    return node


def eval_mean(node, known):
    if isinstance(node, ast.Constant): return float(node.value)
    if isinstance(node, ast.Name): return known[node.id]
    if isinstance(node, ast.UnaryOp):
        v = eval_mean(node.operand, known)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Call):
        return 0.5*(eval_mean(node.args[0],known)+eval_mean(node.args[1],known))
    if isinstance(node, ast.BinOp):
        a,b = eval_mean(node.left,known),eval_mean(node.right,known)
        if isinstance(node.op,ast.Add): return a+b
        if isinstance(node.op,ast.Sub): return a-b
        if isinstance(node.op,ast.Mult): return a*b
    raise ValueError('Unexpected rule expression')


def fit(input_dir):
    prices = pd.read_csv(input_dir/'r5_data.csv')
    rfqs = pd.read_csv(input_dir/'r5_rfqs.csv')
    rules = pd.read_csv(input_dir/'r5_settlement_rules.csv')
    assert list(prices.columns)==['time_s','round','price_version']+PRODUCTS
    assert list(rules['product'])==PRODUCTS
    assert set(rfqs.columns)=={'interval_id','order_id','customer_id','product_id','side','quantity'}
    assert len(prices)==3001 and len(rfqs)==30000
    hist = prices[PRODUCTS].to_numpy(dtype=float)
    assert np.isfinite(hist).all() and (hist>0).all()
    rtrain = np.diff(np.log(hist[:2001,:50]),axis=0)  # 2000 training ticks
    mu = rtrain.mean(axis=0)
    sample_cov = np.cov(rtrain,rowvar=False)
    cov = 0.88*sample_cov + 0.12*np.diag(np.diag(sample_cov))
    chol = np.linalg.cholesky(cov)
    specs = [parse_rule(str(s)) for s in rules.settlement]
    historical_paths = {k:hist[:,i] for i,k in enumerate(PRODUCTS)}
    residuals=[]
    formula_train=[]
    for i in range(50,300):
        k=PRODUCTS[i]
        implied = np.asarray(eval_mean(specs[i],historical_paths),dtype=float)[:2001]
        if not np.all(implied>0): raise ValueError('Nonpositive formula implied value for '+k)
        gap = hist[:2001,i]/implied-1
        x,y = gap[:-1],gap[1:]
        phi = float(np.dot(x-x.mean(),y-y.mean()) / max(np.dot(x-x.mean(),x-x.mean()),1e-30))
        phi = float(np.clip(phi,-0.25,0.995))
        intercept = float(y.mean()-phi*x.mean())
        sd = float(np.std(y-intercept-phi*x,ddof=1))
        residuals.append((phi,intercept,max(sd,1e-9),gap))
        formula_train.append(implied)

    rtrainq = rfqs.loc[rfqs.interval_id<=200].copy().reset_index(drop=True)
    customers = sorted(rtrainq.customer_id.unique())
    assert len(customers)==12
    customer_ids = {c:i for i,c in enumerate(customers)}
    snap = hist[::10,:]  # 301 price interval boundaries
    lookahead = np.log(snap[1:201,:]/snap[:200,:])
    sd10 = np.maximum(lookahead.std(axis=0,ddof=1), 1e-9)
    it = rtrainq.interval_id.to_numpy(int)-1
    pi = rtrainq.product_id.str[1:].astype(int).to_numpy()-1
    si = np.where(rtrainq.side=='BUY',1.0,-1.0)
    z = lookahead[it,pi]/sd10[pi]
    roles_data=[]
    for c in customers:
        m=(rtrainq.customer_id==c).to_numpy()
        nz = z[m]!=0
        n=int(np.sum(m))
        hit=float(np.mean((si[m][nz]*z[m][nz])>0))
        signed_bp=float(np.mean(si[m]*lookahead[it[m],pi[m]])*1e4)
        roles_data.append(dict(customer_id=c,training_rfqs=n,train_immediate_hit_rate=hit,
                               train_immediate_signed_bps=signed_bp,
                               prior_buy_rate=float(np.mean(si[m]>0))))
    ordered=sorted(roles_data,key=lambda v:v['train_immediate_signed_bps'],reverse=True)
    top={r['customer_id'] for r in ordered[:4]}
    bottom={r['customer_id'] for r in ordered[-4:]}
    for v in roles_data:
        c=v['customer_id']
        v['role_hypothesis']='informed' if c in top else 'dumb' if c in bottom else 'neutral'
        direction=1 if c in top else -1 if c in bottom else 0
        estimated=(v['train_immediate_hit_rate']-.5)/.20
        v['baseline_logistic_beta']=float(direction*min(0.35,max(0.08,abs(estimated)))) if direction else 0.0

    # Smoothed customer-product buy propensity, plus customer-level prior.
    cs=rtrainq.customer_id.map(customer_ids).to_numpy(int)
    buys=(rtrainq.side.to_numpy()=='BUY').astype(float)
    buys_by_c=np.bincount(cs,weights=buys,minlength=12)
    counts_by_c=np.bincount(cs,minlength=12)
    customer_p=(buys_by_c+3)/(counts_by_c+6)
    ncp=np.zeros((12,300))
    ycp=np.zeros((12,300))
    np.add.at(ncp,(cs,pi),1)
    np.add.at(ycp,(cs,pi),buys)
    pbuy=(ycp+25*customer_p[:,None])/(ncp+25)
    pbuy=np.clip(pbuy,0.05,0.95)
    # Per-interval tuple pools for preserving short-run RFQ mixture.
    interval_indices=[np.flatnonzero((rtrainq.interval_id.to_numpy()==j)) for j in range(1,201)]
    if any(len(x)!=100 for x in interval_indices):
        raise ValueError('Expected exactly 100 training RFQs per interval')
    return dict(hist=hist,train_returns=rtrain,mu=mu,chol=chol,specs=specs,residuals=residuals,
                sd10=sd10,qtrain=rtrainq,customers=customers,customer_ids=customer_ids,
                roles_data=roles_data,ordered=ordered,pbuy=pbuy,interval_indices=interval_indices,rules=rules)


def schedule(n,profile,seed,scenario=None):
    if scenario: return [scenario]*n
    if profile=='balanced': return [SCENARIOS[i%len(SCENARIOS)] for i in range(n)]
    if n==1000: counts=COMPETITION_COUNTS
    else:
        # Apportion the competition mix for smaller N, preserving total exactly.
        weights=np.array([COMPETITION_COUNTS[k] for k in SCENARIOS],dtype=float)/1000
        raw=weights*n
        cnt=np.floor(raw).astype(int)
        for j in np.argsort(-(raw-cnt))[:n-sum(cnt)]: cnt[j]+=1
        counts=dict(zip(SCENARIOS,map(int,cnt)))
    seq=[k for k in SCENARIOS for _ in range(counts[k])]
    np.random.default_rng(seed).shuffle(seq)
    return seq


def simulate_prices(fitdata,seed,scenario,attempt=0):
    rng=np.random.default_rng(seed+attempt*1013904223)
    n=1000
    s=np.ones(n)
    if scenario=='stationary_bootstrap':
        # Shared blocks across all 50 assets, random block length, average 10 ticks.
        hist=fitdata['train_returns']
        returns=np.empty((n,50))
        j=int(rng.integers(len(hist)))
        for t in range(n):
            if t and rng.random()<0.1: j=int(rng.integers(len(hist)))
            returns[t]=hist[j]
            j=(j+1)%len(hist)
    else:
        returns=rng.standard_normal((n,50))@fitdata['chol'].T+fitdata['mu']
    if scenario=='volatility_spike':
        s[:]=1.45; s[350:500]=2.50; s[770:830]=1.90
        returns=(returns-fitdata['mu'])*s[:,None]+fitdata['mu']
    if scenario=='crash_correlation':
        s[:]=1.35; s[280:500]=1.95
        returns=(returns-fitdata['mu'])*s[:,None]+fitdata['mu']
        # Short, mostly common negative jump regime; recovery later. Stress design assumption.
        returns[275:300]+=-.00065
        returns[660:720]+=.00019
        returns[280:500]+=rng.normal(0,.0015,size=(220,1))
    # Fix run's starting state at a training-period interval boundary.
    start=int(rng.integers(0,200))*10
    values={}
    base_start=fitdata['hist'][start,:50]
    base_px=base_start[None,:]*np.exp(np.vstack((np.zeros((1,50)),np.cumsum(returns,axis=0))))
    for i,k in enumerate(BASE): values[k]=base_px[:,i]
    eps_mult=s
    for i in range(50,300):
        k=PRODUCTS[i]
        formula=np.asarray(eval_mean(fitdata['specs'][i],values),float)
        phi,intercept,sd,train_gap=fitdata['residuals'][i-50]
        gap=np.empty(n+1)
        gap[0]=float(train_gap[start])
        e=rng.normal(0,sd,size=n)*eps_mult
        for t in range(n): gap[t+1]=intercept+phi*gap[t]+e[t]
        values[k]=formula*(1+gap)
    pm=np.column_stack([values[k] for k in PRODUCTS])
    if not np.isfinite(pm).all() or (pm<=0).any():
        raise ValueError('Non-positive or non-finite synthetic prices; seed '+str(seed))
    price=pd.DataFrame(pm,columns=PRODUCTS)
    price.insert(0,'price_version',np.arange(1,n+2,dtype=int))
    price.insert(0,'round',np.minimum(np.arange(n+1)//10+1,101))
    price.insert(0,'time_s',np.arange(n+1)*0.5)
    return price,pm,rng,s


def role_and_beta(fitdata,scenario):
    roles={r['customer_id']:r['role_hypothesis'] for r in fitdata['roles_data']}
    beta={r['customer_id']:r['baseline_logistic_beta'] for r in fitdata['roles_data']}
    if scenario=='informedness_weak':
        beta={k:v*.20 for k,v in beta.items()}
    elif scenario=='informedness_reversed':
        beta={k:-v for k,v in beta.items()}
        roles={c:('dumb' if v=='informed' else 'informed' if v=='dumb' else 'neutral') for c,v in roles.items()}
    elif scenario=='role_ratio_reversed':
        rank=[r['customer_id'] for r in fitdata['ordered']]
        info=set(rank[:2]); dumb=set(rank[-6:])
        roles={c:('informed' if c in info else 'dumb' if c in dumb else 'neutral') for c in rank}
        beta={c:(max(.12,abs(beta[c])) if c in info else -max(.12,abs(beta[c])) if c in dumb else 0.0) for c in rank}
    return roles,beta


def simulate_rfqs(fitdata,pm,rng,s,scenario,quantity_exponent=0.50, common_factor_weight=0.25):
    """Preserve empirical (customer,product,quantity) tuples; condition sides on shared future factor.

    The latent future-price signal is used ONLY to GENERATE customer sides, never passed to dealers.
    sqrt(quantity) weighting follows the quantity-weighted flow hypothesis from Round 3;
    it is an analyst stress assumption, NOT an estimated Round 5 customer model.
    """
    train=fitdata['qtrain']; pools=fitdata['interval_indices']
    chosen=[]
    for i in range(100):
        center=int(rng.integers(200))
        base=rng.permutation(pools[center])
        near=np.concatenate([pools[(center+k)%200] for k in (-2,-1,1,2)])
        extra=rng.choice(near,size=50,replace=False)
        idx=np.concatenate((base,extra))
        rng.shuffle(idx)
        chosen.append(idx)
    ids=np.concatenate(chosen)
    out=train.iloc[ids][['customer_id','product_id','quantity']].reset_index(drop=True).copy()
    interval=np.repeat(np.arange(100),150)
    prod=out.product_id.str[1:].astype(int).to_numpy()-1
    cust=out.customer_id.map(fitdata['customer_ids']).to_numpy(dtype=int)
    roles,beta=role_and_beta(fitdata,scenario)
    beta_v=np.array([beta[c] for c in out.customer_id])
    product_fwd=np.log(pm[10*(interval+1),prod]/pm[10*interval,prod])
    product_scale=np.maximum(fitdata['sd10'][prod]*np.maximum(1.0,s[10*interval]),1e-8)
    local_z=np.clip(product_fwd/product_scale,-4,4)
    # Shared market-factor component introduces cross-product customer information.
    base_fwd=np.log(pm[10*np.arange(1,101),:50]/pm[10*np.arange(100),:50])
    common=base_fwd.mean(axis=1)
    common_sd=max(float(np.std(common[:70],ddof=1)),1e-8)
    common_z=np.clip(common[interval]/(common_sd*np.maximum(1.,s[10*interval])),-4,4)
    q=np.maximum(out['quantity'].to_numpy(float),1.)
    q_weight=np.clip((q/4.)**quantity_exponent,0.40,2.2)
    z=(1-common_factor_weight)*local_z + common_factor_weight*common_z
    base_p=fitdata['pbuy'][cust,prod]
    logit=np.log(base_p/(1-base_p))
    prob=1/(1+np.exp(-np.clip(logit+beta_v*q_weight*z,-20,20)))
    out['side']=np.where(rng.random(len(out))<prob,'BUY','SELL')
    out['quantity']=out['quantity'].astype(int)
    out.insert(0,'order_id',[f'r{i}-{j}' for i in range(1,101) for j in range(1,151)])
    out.insert(0,'interval_id',interval+1)
    out=out[['interval_id','order_id','customer_id','product_id','side','quantity']]
    return out,roles,beta,product_fwd

def verify(price,rfqs,pm,fitdata,rolemap):
    if price.shape!=(1001,303): raise AssertionError('Wrong price shape')
    if rfqs.shape!=(15000,6): raise AssertionError('Wrong RFQ shape')
    if not np.array_equal(rfqs.groupby('interval_id').size().to_numpy(),np.full(100,150)):
        raise AssertionError('Wrong RFQs per interval')
    if rfqs.order_id.nunique()!=15000: raise AssertionError('Nonunique IDs')
    if not ((pm>0)&np.isfinite(pm)).all(): raise AssertionError('Invalid price')
    if not set(rfqs.side)=={'BUY','SELL'}: raise AssertionError('Missing trade side')
    if not set(rfqs.customer_id).issubset(set(fitdata['customers'])):
        raise AssertionError('Invalid customer')
    if not set(rfqs.product_id).issubset(set(PRODUCTS)): raise AssertionError('Invalid product')
    base=np.diff(np.log(pm[:,:50]),axis=0)
    vol=float(np.median(np.std(base,axis=0,ddof=1))*10000)
    gaps=[]; phis=[]
    known={k:pm[:,i] for i,k in enumerate(PRODUCTS)}
    for i in range(50,300):
        f=np.asarray(eval_mean(fitdata['specs'][i],known),float)
        z=pm[:,i]/f-1
        gaps.append(np.median(np.abs(z)))
        phis.append(np.corrcoef(z[:-1],z[1:])[0,1])
    p=rfqs.product_id.str[1:].astype(int).to_numpy()-1
    intervals=rfqs.interval_id.to_numpy(int)-1
    forward=np.log(pm[10*(intervals+1),p]/pm[10*intervals,p])
    side=np.where(rfqs.side=='BUY',1,-1)
    customer=[]
    for c in fitdata['customers']:
        m=(rfqs.customer_id==c).to_numpy() & (forward!=0)
        customer.append(dict(customer_id=c,role=rolemap[c],n=int(m.sum()),
            hit_rate=float(np.mean((forward[m]*side[m])>0)),
            signed_markout_bp=float(1e4*np.mean(forward[m]*side[m]))))
    summary=dict(median_base_tick_vol_bp=round(vol,5),
        median_abs_relative_formula_gap_pct=round(float(np.median(gaps))*100,6),
        median_formula_gap_lag1_acf=round(float(np.median(phis)),6),
        rfqs=15000,intervals=100,products=300,
        informed_n=sum(v=='informed' for v in rolemap.values()),
        dumb_n=sum(v=='dumb' for v in rolemap.values()),
        neutral_n=sum(v=='neutral' for v in rolemap.values()),
        customers=customer)
    return summary




# GAN customer-side inference (checkpoint was trained offline on R5 intervals 1-200).
# Training code is deliberately not required during generation; NumPy is enough.
def feature_matrix(frame, local_z, common_z, customer_ids):
    """Public tuple descriptors + *generator-private future return*, never given to bots."""
    n=len(frame)
    cm={x:i for i,x in enumerate(customer_ids)}
    ci=frame['customer_id'].map(cm).to_numpy()
    if pd.isna(ci).any(): raise ValueError('Unknown customer')
    ci=ci.astype(int)
    pi=frame['product_id'].str[1:].astype(int).to_numpy()-1
    if ((pi<0)|(pi>=300)).any(): raise ValueError('Bad product')
    q=frame['quantity'].to_numpy(dtype=float)
    qo=np.searchsorted([2,4,10],q)
    if not np.isin(q,[2,4,10]).all(): raise ValueError('Bad quantity')
    c=np.zeros((n,12),np.float32); c[np.arange(n),ci]=1
    p=np.zeros((n,6),np.float32); p[np.arange(n),pi//50]=1
    quant=np.zeros((n,3),np.float32); quant[np.arange(n),qo]=1
    rest=np.stack([pi.astype(float)/299, np.clip(local_z,-5,5)/2.5,
                   np.clip(common_z,-5,5)/2.5, np.sqrt(q/4.)],axis=1).astype(np.float32)
    return np.hstack((c,p,quant,rest)).astype(np.float32)


def model_load(path):
    with np.load(path,allow_pickle=False) as d:
        m={k:d[k].copy() for k in d.files}
    assert len(m['customer_ids'])==12
    for k in ('0_weight','0_bias','2_weight','2_bias','4_weight','4_bias'):
        if k not in m: raise ValueError('Invalid trained GAN model: missing '+k)
    if int(m['n_features'][0])!=25:raise ValueError('Incompatible feature dimensions')
    return m


def buy_prob(m,x,rng):
    """Numpy-only inference from PyTorch exported G, with noise controlling stochasticity."""
    z=rng.standard_normal((len(x),int(m['noise_dim'][0]))).astype('float32')
    h=np.hstack((x,z))
    h=np.maximum(h@m['0_weight'].T + m['0_bias'],
                 .2*(h@m['0_weight'].T + m['0_bias']))
    h2=h@m['2_weight'].T + m['2_bias']
    h2=np.maximum(h2,.2*h2)
    logits=(h2@m['4_weight'].T+m['4_bias']).reshape(-1)
    return 1/(1+np.exp(-np.clip(logits,-20,20)))


def gan_sides(fitdata,rfq,pm,rng,gan):
    it=rfq.interval_id.to_numpy(int)-1
    pi=rfq.product_id.str[1:].astype(int).to_numpy()-1
    loc=np.log(pm[10*(it+1),pi]/pm[10*it,pi])/fitdata['sd10'][pi]
    bx=np.log(pm[10*np.arange(1,101),:50]/pm[10*np.arange(100),:50])
    common=bx.mean(axis=1)
    train_common=np.diff(np.log(fitdata['hist'][:2001:10,:50]),axis=0).mean(axis=1)
    com_sd=max(float(train_common.std(ddof=1)),1e-9)
    com=common[it]/com_sd
    customers=[str(v) for v in gan['customer_ids']]
    cond=feature_matrix(rfq,loc,com,customers)
    p=buy_prob(gan,cond,rng)
    rfq=rfq.copy()
    rfq['side']=np.where(rng.random(len(p))<p,'BUY','SELL')
    return rfq,{'avg_buy_probability':float(np.mean(p)),
                'std_buy_probability':float(np.std(p)),
                'pct_probability_above_0_55':float(np.mean(p>0.55)),
                'pct_probability_below_0_45':float(np.mean(p<0.45))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent
    parser.add_argument('--input-dir', default=str(root/'r5'),
                        help='Folder containing original R5 historical CSV inputs')
    parser.add_argument('--gan-model', default=str(root/'gan_model'/'round5_cgan.npz'),
                        help='Pretrained offline conditional GAN checkpoint; only needed for GAN scenario')
    parser.add_argument('--output', default='R5_SYNTHETIC_OUTPUT')
    parser.add_argument('--sessions', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261103)
    parser.add_argument('--profile', choices=('balanced', 'competition'), default='balanced')
    parser.add_argument('--scenario', choices=SCENARIOS, default=None)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--quantity-exponent', type=float, default=0.5,
                        help='RFQ quantity exponent, 0=unweighted, 1=linear')
    parser.add_argument('--common-factor-weight', type=float, default=0.25,
                        help='Weight of shared base-product return in statistical RFQ-side signal')
    args = parser.parse_args()
    if args.sessions < 1: parser.error('--sessions must be >= 1')
    if not 0 <= args.quantity_exponent <= 1: parser.error('--quantity-exponent must be in [0,1]')
    if not 0 <= args.common_factor_weight <= 1: parser.error('--common-factor-weight must be in [0,1]')
    out = Path(args.output)
    if out.exists() and (out/'session_plan.csv').exists():
        parser.error('Output already has a session plan. Choose a new --output to prevent mixing tapes.')
    out.mkdir(parents=True,exist_ok=True)
    types = schedule(args.sessions, args.profile, args.seed, args.scenario)
    plan = [dict(session=f'{i:04d}', scenario=t, seed=int(args.seed+i*1000003),
                 intervals=100, rfqs=15000, price_snapshots=1001, products=300)
            for i,t in enumerate(types,1)]
    pd.DataFrame(plan).to_csv(out/'session_plan.csv',index=False)
    if args.plan_only:
        print('Created plan for',len(plan),'sessions:',out/'session_plan.csv')
        return
    fitted = fit(Path(args.input_dir))
    pd.DataFrame(fitted['roles_data']).to_csv(out/'customer_role_hypotheses.csv',index=False)
    gan_model = model_load(Path(args.gan_model)) if 'conditional_gan_customers' in types else None
    validations = []
    for number,item in enumerate(plan,1):
        seed=item['seed']; scenario=item['scenario']
        price_scenario = 'gaussian_calibrated' if scenario=='conditional_gan_customers' else scenario
        for attempt in range(8):
            try:
                price,pm,rng,scale=simulate_prices(fitted,seed,price_scenario,attempt)
                break
            except ValueError as exc:
                if attempt==7: raise ValueError(f'Cannot generate session {number}: {exc}') from exc
        # GAN replaces BUY/SELL only. (customer, product, quantity) tuples retain the R5 empirical mixture.
        rq,roles,_,_=simulate_rfqs(fitted,pm,rng,scale,price_scenario,
                                   args.quantity_exponent,args.common_factor_weight)
        extras={}
        if scenario=='conditional_gan_customers':
            rq,extras=gan_sides(fitted,rq,pm,rng,gan_model)
        stats=verify(price,rq,pm,fitted,roles)
        dest=out/f'session_{number:04d}'
        dest.mkdir(exist_ok=False)
        price.to_csv(dest/'r5_data.csv',index=False,float_format='%.6f')
        rq.to_csv(dest/'r5_rfqs.csv',index=False)
        fitted['rules'].to_csv(dest/'r5_settlement_rules.csv',index=False)
        pd.DataFrame(stats['customers']).to_csv(dest/'customer_hit_rate_diagnostics.csv',index=False)
        if extras:
            (dest/'GAN_SAMPLING_INFO.json').write_text(json.dumps({**extras,
                'training':'first 200 R5 historical intervals','model':Path(args.gan_model).name,
                'note':'Generator sees future returns; bots do not. GAN is an experimental local test.'},indent=2))
        item['generation_retry']=attempt
        validations.append({**{k:v for k,v in stats.items() if k!='customers'},
                            **extras,'session':number,'scenario':scenario})
        print(f'[{number}/{len(plan)}] {scenario} | {dest} | 15000 RFQs',flush=True)
    pd.DataFrame(validations).to_csv(out/'scenario_validation.csv',index=False)
    pd.DataFrame(plan).to_csv(out/'session_plan.csv',index=False)
    manifest=dict(model='HYBRID R5 RESEARCH GENERATOR (NOT OFFICIAL)',
                  calibration='R5 historical intervals 1-200; 201-300 held out',
                  scenarios=list(SCENARIOS),
                  type_counts={s:types.count(s) for s in SCENARIOS},
                  quantity_exponent=args.quantity_exponent,
                  common_factor_weight=args.common_factor_weight,
                  gan_checkpoint=Path(args.gan_model).name if gan_model is not None else None,
                  limitations=['R5 customer information not significant at 5% FDR in holdout',
                               'GAN improvement over baseline is very small',
                               'Hidden rival quotes and acceptance limits are not in the input tape',
                               'Market regime proportions are deliberately selected for stress testing',
                               'No hidden future-value features are provided to bots'],
                  sessions=plan)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    print('Saved',len(plan),'sessions:',out)

if __name__=='__main__':
    main()
