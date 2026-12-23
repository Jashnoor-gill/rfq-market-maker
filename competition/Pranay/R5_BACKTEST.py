#!/usr/bin/env python3
"""Round 5 RESEARCH head-to-head replay using the USER-SUPPLIED rfq.engine.Engine.

Runs scripted local bots, no websockets/time-based exchange service. It uses real Engine methods
for auction matching, accounting, customer limits, fills, fees, limit checks and settlement.
NOT official competition timing: Python callbacks are deterministic, at interval open and final tick.
"""
import argparse, ast, csv, glob, hashlib, importlib.util, json, math, random, statistics, sys, time
from collections import defaultdict
from pathlib import Path
from uuid import uuid4
from rfq.engine import Engine
from rfq.models import HostConfig, Product, ReplayCustomers
from rfq.sdk import round_quote, round_lot

ROOT = Path(__file__).resolve().parent
PRODS=[f'P{i:03d}' for i in range(1,301)]

class MemoryStore:
    """Fast in-memory Store interface; user-submitted actions always have unique IDs."""
    def __init__(self):
        self.session_id=uuid4().hex
        self.seq=0
        self.action_cache={}
    def lookup(self,name,action_id):
        return self.action_cache.get((name,action_id))
    def commit(self,events,accounts=None,action=None):
        if action:
            name,action_id,request,response=action
            self.action_cache[(name,action_id)]=(request,response)
        result=[]
        for target,event in events:
            self.seq+=1
            result.append((target,{**event,'seq':self.seq,'session_id':self.session_id}))
        return result


def read_specs(path):
    """Read PRODUCT_SPECS *literally*, without importing unavailable kit modules."""
    tree=ast.parse(Path(path).read_text(encoding='utf8'))
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PRODUCT_SPECS' for t in node.targets):
            result=ast.literal_eval(node.value)
            if list(result)!=PRODS: raise ValueError('Round 5 PRODUCT_SPECS must enumerate P001..P300')
            return result
    raise ValueError('No PRODUCT_SPECS in Round 5 exchange file')


def rule_tree(s):
    if s.strip()=='LAST_PRICE': return None
    expression=ast.parse(s,mode='eval').body
    allowed=(ast.Name,ast.Constant,ast.Load,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.UAdd,ast.USub,ast.Call)
    for n in ast.walk(expression):
        if not isinstance(n,allowed): raise ValueError('Unsupported settlement syntax: '+s)
        if isinstance(n,ast.Name) and n.id not in PRODS and n.id!='rand': raise ValueError('Invalid settlement ref '+n.id)
        if isinstance(n,ast.Call) and (not isinstance(n.func,ast.Name) or n.func.id!='rand' or len(n.args)!=2 or n.keywords):
            raise ValueError('Invalid rand term '+s)
    return expression


def resolve_rule(node,known,rng):
    if isinstance(node,ast.Constant): return float(node.value)
    if isinstance(node,ast.Name): return known[node.id]
    if isinstance(node,ast.UnaryOp):
        v=resolve_rule(node.operand,known,rng)
        return -v if isinstance(node.op,ast.USub) else v
    if isinstance(node,ast.BinOp):
        a=resolve_rule(node.left,known,rng);b=resolve_rule(node.right,known,rng)
        if isinstance(node.op,ast.Add): return a+b
        if isinstance(node.op,ast.Sub): return a-b
        if isinstance(node.op,ast.Mult): return a*b
    if isinstance(node,ast.Call):
        lo=resolve_rule(node.args[0],known,rng);hi=resolve_rule(node.args[1],known,rng)
        if lo>hi: raise ValueError('rand(lo,hi) lo > hi')
        return rng.uniform(lo,hi)
    raise ValueError('Unsupported expression: '+repr(node))

class R5PriceReplay:
    """Exact tape; settlement rule DAG with one hidden rand draw per rand term per session."""
    def __init__(self,data_csv,rules_csv,seed):
        with open(data_csv,encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            if reader.fieldnames!=['time_s','round','price_version']+PRODS:
                raise ValueError('Price CSV must have exact original 300 product columns')
            self.rows=[{k:float(r[k]) for k in PRODS} for r in reader]
        if len(self.rows)!=1001: raise ValueError(f'Expected 1001 price snapshots, got {len(self.rows)}')
        with open(rules_csv,encoding='utf-8-sig',newline='') as f:
            raw=list(csv.DictReader(f))
        if [r['product'] for r in raw]!=PRODS: raise ValueError('Settlement rule product order mismatch')
        self.rules=[rule_tree(r['settlement']) for r in raw]
        self.settle_rng=random.Random(int(seed)+574993)
    def initialise(self,products,rng):
        if set(products)!=set(PRODS): raise ValueError('Product set mismatch')
        return 0,dict(self.rows[0])
    def step(self,state,dt_seconds,rng):
        j=min(state+1,len(self.rows)-1)
        return j,dict(self.rows[j])
    def settle(self,state):
        known={k:self.rows[state][k] for k in PRODS[:50]}
        for k,tree in zip(PRODS[50:],self.rules[50:]):
            known[k]=resolve_rule(tree,known,self.settle_rng)
        return known


def load_dealers(spec):
    files=sorted(dict.fromkeys(glob.glob(spec)))
    if not files: raise ValueError('No bot files match '+spec)
    dealers=[]
    for i,path in enumerate(files):
        p=Path(path);name=p.stem
        module_spec=importlib.util.spec_from_file_location('r5_local_bot_'+str(i),str(p.resolve()))
        module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
        if not hasattr(module,'Dealer'): raise ValueError(f'{p}: missing Dealer class')
        dealers.append((name,p,module.Dealer))
    if len({d[0] for d in dealers})!=len(dealers): raise ValueError('Duplicate bot names')
    return dealers


def dd(values):
    high=0.;worst=0.
    for v in values:
        high=max(high,v);worst=max(worst,high-v)
    return worst


def send(engine,name,body,stats):
    message={**body,'action_id':uuid4().hex}
    ev=engine.action(name,message)
    for who,data in ev:
        if who!=name or data.get('type')!='ack':continue
        if data.get('status')=='rejected': stats[name]['rejections']+=1
        stats[name]['rejections']+=len(data.get('errors',{}))


def do_quote(engine,name,bot,market,portfolio,stats):
    started=time.perf_counter()
    quotes=bot.quote(market['active_orders'],market,portfolio)
    callback_ms=(time.perf_counter()-started)*1000
    stats[name]['max_callback_ms']=max(stats[name]['max_callback_ms'],callback_ms)
    if callback_ms>1000: raise TimeoutError(f'quote callback {callback_ms:.1f}ms > 1000ms')
    if quotes is None: return
    if not isinstance(quotes,dict):raise TypeError('quote must return dict')
    if set(quotes)-{o['order_id'] for o in market['active_orders']}:
        raise ValueError('quote includes unknown order')
    for o in market['active_orders']:
        oid=o['order_id']
        if oid in quotes and quotes[oid] is not None:
            x=float(quotes[oid]);tick=market['products'][o['product_id']]['tick_size']
            if not math.isfinite(x) or x<=0: raise ValueError('Invalid quote')
            quotes[oid]=round_quote(x,tick,o['side'])
    if len(quotes)>1000:raise ValueError('Excess quotes')
    send(engine,name,{'type':'quotes','interval_id':engine.interval_id,'quotes':quotes},stats)


def do_hedge(engine,name,bot,market,portfolio,stats):
    started=time.perf_counter()
    trades=bot.hedge(market,portfolio) if callable(getattr(bot,'hedge',None)) else []
    callback_ms=(time.perf_counter()-started)*1000
    stats[name]['max_callback_ms']=max(stats[name]['max_callback_ms'],callback_ms)
    if callback_ms>1000: raise TimeoutError(f'hedge callback {callback_ms:.1f}ms > 1000ms')
    if trades is None: return
    items=[]
    for trade in trades:
        if isinstance(trade,dict):
            x={k:trade[k] for k in ('product_id','side','quantity')}
        else:
            x=dict(zip(('product_id','side','quantity'),trade))
        if x.get('quantity'):
            x['quantity']=float(x['quantity'])
            if x['quantity']>0:items.append(x)
    if items:send(engine,name,{'type':'trades','price_version':engine.price_version,'trades':items},stats)


def run_session(data_dir, specs, dealer_definitions, seed, quote_ticks='both'):
    price_model=R5PriceReplay(data_dir/'r5_data.csv',data_dir/'r5_settlement_rules.csv',seed)
    customers=ReplayCustomers.from_csv(data_dir/'r5_rfqs.csv',limit_offset=(0.05,0.25))
    product_specs=[Product(product_id=k,initial_price=price_model.rows[0][k],**specs[k]) for k in PRODS]
    # Match supplied engine defaults, and Round 5 replay demo's documented hidden limit-offset range.
    config=HostConfig(products=product_specs,price_model=price_model,customer_model=customers,
        seed=int(seed),price_ticks_per_interval=10,penalty_checkpoints='interval',
        reject_breaching_trades=True,customer_fills_respect_limits=False)
    engine=Engine(config,MemoryStore())
    for name,_,_ in dealer_definitions:engine.register(name)
    dealer={};stats={};valid={};err={};equity={}
    products={k:vars(p).copy() for k,p in engine.products.items()}
    for name,_,cls in dealer_definitions:
        stats[name]={'rejections':0,'max_callback_ms':0.};equity[name]=[0.];valid[name]=True;err[name]=''
        try:dealer[name]=cls()
        except Exception as e:valid[name]=False;err[name]='init: '+repr(e)
    rejected_breach={name:0 for name in dealer}
    for interval in range(1,101):
        if engine.interval_id!=interval:raise RuntimeError(f'Unexpected interval {engine.interval_id}, expected {interval}')
        for tick in range(10):
            if tick:engine.tick()
            market={**engine.market(),'products':products}
            if tick==0 or (quote_ticks=='both' and tick==9) or quote_ticks=='all':
                for name,_,_ in dealer_definitions:
                    if not valid[name]:continue
                    try:do_quote(engine,name,dealer[name],market,engine.portfolio(name),stats)
                    except Exception as e:valid[name]=False;err[name]=f'interval {interval} quote: {e!r}'
            if tick==0 or tick==9:
                for name,_,_ in dealer_definitions:
                    if not valid[name]:continue
                    try:do_hedge(engine,name,dealer[name],market,engine.portfolio(name),stats)
                    except Exception as e:valid[name]=False;err[name]=f'interval {interval} hedge: {e!r}'
            for name,_,_ in dealer_definitions:equity[name].append(engine.portfolio(name)['pnl'])
        # This official Engine call applies interval penalties, matches all RFQs, and advances prices.
        engine.advance(final=(interval==100))
        market={**engine.market(),'products':products}
        for name,_,_ in dealer_definitions:
            equity[name].append(engine.portfolio(name)['pnl'])
            if not valid[name]:continue
            try:do_hedge(engine,name,dealer[name],market,engine.portfolio(name),stats)
            except Exception as e:valid[name]=False;err[name]=f'interval {interval} post-match hedge: {e!r}'
    engine.finish()
    rows=[]
    for name,_,_ in dealer_definitions:
        p=engine.portfolio(name);equity[name].append(p['pnl']);a=engine.accounts[name]
        rows.append(dict(bot=name,pnl=p['pnl'],customer_fills=a['customer_trades'],
            customer_notional=a['customer_notional'],exchange_trades=a['exchange_trades'],
            exchange_notional=a['exchange_notional'],fees_paid=a['fees_paid'],
            penalties_paid=a['penalties_paid'],max_drawdown=dd(equity[name]),
            rejections=stats[name]['rejections'],max_callback_ms=stats[name]['max_callback_ms'],
            valid=valid[name],error=err[name]))
    return rows


def dense_rank(items,key):
    vals=sorted({key(x) for x in items},reverse=True)
    return {v:i+1 for i,v in enumerate(vals)}


def point_allocation(rows,key,weight,eligible):
    active=sorted((r for r in rows if eligible(r)),key=key,reverse=True)
    n=len(rows)
    result={};i=0
    while i<len(active):
        j=i+1
        while j<len(active) and key(active[j])==key(active[i]):j+=1
        v=sum(weight*((n-position)/n)**2 for position in range(i,j))/(j-i)
        for r in active[i:j]:result[r['bot']]=(i+1,round(v,6))
        i=j
    return result


def aggregate(rows,expected_sessions):
    bybot=defaultdict(list)
    for r in rows:bybot[r['bot']].append(r)
    totals=[]
    for name,rs in sorted(bybot.items()):
        pnl=[float(x['pnl']) for x in rs]
        avg=statistics.mean(pnl)
        sd=statistics.stdev(pnl) if len(pnl)>1 else None
        complete=len(rs)==expected_sessions and all(x['valid'] for x in rs)
        total=dict(bot=name,sessions=len(rs),expected_sessions=expected_sessions,
            complete=complete,failed_sessions=sum(not x['valid'] for x in rs),
            missing_sessions=expected_sessions-len(rs),avg_pnl=avg,total_pnl=sum(pnl),
            median_pnl=statistics.median(pnl),pnl_std=sd,
            sharpe_per_session=avg/sd if sd and sd>1e-12 else None,
            positive_session_rate=sum(x>0 for x in pnl)/len(pnl),
            worst_session_pnl=min(pnl),max_session_drawdown=max(float(x['max_drawdown']) for x in rs),
            cumulative_session_drawdown=dd([sum(pnl[:i]) for i in range(1,len(pnl)+1)]),
            total_customer_notional=sum(float(x['customer_notional']) for x in rs),
            total_fills=sum(int(x['customer_fills']) for x in rs),
            total_exchange_trades=sum(int(x['exchange_trades']) for x in rs),
            total_exchange_notional=sum(float(x['exchange_notional']) for x in rs),
            total_fees=sum(float(x['fees_paid']) for x in rs),
            total_penalties=sum(float(x['penalties_paid']) for x in rs),
            total_rejections=sum(int(x['rejections']) for x in rs),
            max_callback_ms=max(float(x['max_callback_ms']) for x in rs))
        total['ps_eligible']=bool(complete and avg>0)
        totals.append(total)
    for col,rankcol in [('avg_pnl','pnl_rank'),('total_customer_notional','customer_volume_rank'),
                        ('total_fills','customer_fills_rank')]:
        ranking=dense_rank(totals,lambda r:round(r[col],2) if col!='total_fills' else r[col])
        for r in totals:r[rankcol]=ranking[round(r[col],2) if col!='total_fills' else r[col]]
    # Round 5 uses the same quadratic PS rank rule as Round 4 (user-confirmed).
    # The displayed ranks are local to the bots evaluated together, not the event leaderboard.
    for key,weight,name in [(lambda r:round(r['avg_pnl']+1e-10,2),1000,'pnl'),
                             (lambda r:round(r['total_customer_notional']+1e-10,2),500,'volume'),
                             (lambda r:r['total_fills'],500,'fills')]:
        eligibility=(lambda r:r['ps_eligible'] and r['total_fills']>0) if name!='pnl' else (lambda r:r['ps_eligible'])
        scores=point_allocation(totals,key,weight,eligibility)
        for r in totals:
            rank,points=scores.get(r['bot'],(None,0.0))
            r['ps_'+name+'_rank']=rank;r['ps_'+name+'_points']=points
    for r in totals:r['ps_total_points']=round(sum(r[f'ps_{k}_points'] for k in ['pnl','volume','fills']),6)
    # Only eligible bots receive PS ranks. Disqualified/invalid bots are unranked,
    # rather than all being incorrectly called PS rank 1 when all score zero.
    psr=dense_rank([r for r in totals if r['ps_eligible']],lambda r:r['ps_total_points'])
    for r in totals:
        r['ps_rank']=psr[r['ps_total_points']] if r['ps_eligible'] else None
    return sorted(totals,key=lambda r:(not r['ps_eligible'],-r['ps_total_points'],-r['avg_pnl'],r['bot']))


def rank_summary(row):
    """Human-readable CSV with requested rank/PnL/risk fields first."""
    fields=('bot','ps_rank','pnl_rank','avg_pnl','total_pnl',
            'customer_volume_rank','customer_fills_rank',
            'max_session_drawdown','cumulative_session_drawdown',
            'sharpe_per_session','ps_total_points',
            'ps_pnl_points','ps_volume_points','ps_fills_points',
            'total_customer_notional','total_fills',
            'total_fees','total_penalties','positive_session_rate',
            'sessions','expected_sessions','ps_eligible','complete')
    return {field:row[field] for field in fields}


def csv_write(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(rows[0]);extra=sorted({k for row in rows for k in row}-set(keys));keys+=extra
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)


def load_plan(root):
    with open(root/'session_plan.csv',encoding='utf8',newline='') as f:plan=list(csv.DictReader(f))
    if not plan:raise ValueError('No sessions in plan')
    return plan


def report(output,plan,cache):
    rows=[];scenario_groups=defaultdict(list);counts=defaultdict(int)
    for spec in plan:
        sf=cache/f"session_{int(spec['session']):04d}.json"
        if not sf.exists():continue
        data=json.loads(sf.read_text(encoding='utf8'))
        if data['scenario']!=spec['scenario']:
            raise ValueError('Cached scenario mismatch '+str(sf))
        counts[data['scenario']]+=1
        for r in data['rows']:
            row={**r,'session':spec['session'],'scenario':spec['scenario']}
            rows.append(row);scenario_groups[data['scenario']].append(row)
    if not rows:raise ValueError('No completed sessions in cache')
    bots=sorted({r['bot'] for r in rows});n_sessions=sum(counts.values())
    csv_write(output/'session_details.csv',rows)
    all_ranks=aggregate(rows,n_sessions)
    csv_write(output/'overall_leaderboard.csv',all_ranks)
    csv_write(output/'ranking_summary.csv',[rank_summary(r) for r in all_ranks])
    for scenario,rr in sorted(scenario_groups.items()):
        ranks=aggregate(rr,counts[scenario])
        csv_write(output/'by_scenario'/f'{scenario}_leaderboard.csv',ranks)
        csv_write(output/'by_scenario'/f'{scenario}_ranking_summary.csv',[rank_summary(r) for r in ranks])
    csv_write(output/'session_counts.csv',[{'scenario':k,'completed_sessions':v} for k,v in sorted(counts.items())])
    print(f'CSV updated: {n_sessions} completed sessions, {len(bots)} bots, {len(counts)} scenarios: {output}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',default='R5_HYBRID_SYNTHETIC')
    parser.add_argument('--bots',default='bots/*.py')
    parser.add_argument('--output',default='RESULTS_R5')
    parser.add_argument('--max-sessions',type=int,default=0,help='0 = all generated sessions')
    parser.add_argument('--report-only',action='store_true',help='Recompute CSV from existing cached session JSON')
    parser.add_argument('--quote-ticks',choices=['start','both','all'],default='both')
    parser.add_argument('--force',action='store_true',help='Overwrite any completed cache files')
    args=parser.parse_args()
    root=Path(args.data_root);out=Path(args.output);cache=out/'_session_cache';cache.mkdir(parents=True,exist_ok=True)
    plan=load_plan(root)
    if args.max_sessions>0:plan=plan[:args.max_sessions]
    if not args.report_only:
        specs=read_specs(ROOT/'r5'/'r5_exchange.py')
        definitions=load_dealers(args.bots)
        print('Head-to-head:',len(definitions),'bots; Round 5 300 products; source r5_exchange.py')
        for i,spec in enumerate(plan,1):
            idnum=int(spec['session']);session_dir=root/f'session_{idnum:04d}'
            dest=cache/f'session_{idnum:04d}.json'
            if dest.exists() and not args.force:
                print(f'[{i}/{len(plan)}] cached {spec["scenario"]}',flush=True);continue
            before=time.perf_counter()
            rr=run_session(session_dir,specs,definitions,int(spec['seed']),args.quote_ticks)
            data={'session':idnum,'scenario':spec['scenario'],'rows':rr,
                  'runtime_seconds':time.perf_counter()-before,
                  'engine':'user-supplied rfq.engine.Engine',
                  'scoring':'Round 5 quadratic PS: weights 1000/500/500; local field only'}
            temporary=dest.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2),encoding='utf8');temporary.replace(dest)
            print(f'[{i}/{len(plan)}] {spec["scenario"]} complete: {len(rr)} bots, {data["runtime_seconds"]:.1f}s',flush=True)
            # Allow recovery if interrupted; calculate per completed session.
            report(out,plan[:i],cache)
    report(out,plan,cache)

if __name__=='__main__':main()
