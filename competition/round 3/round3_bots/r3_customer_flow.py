"""Standalone research Dealer; original-only calibration. No file/network reads."""
import math
from rfq.sdk import round_quote
PARAMS = {'B7TR/A': -0.014203, 'B7TR/B': -0.022234, 'B7TR/C': -0.088573, 'CN1W/A': -0.024624, 'CN1W/B': -0.043653, 'CN1W/C': -0.005419, 'FK5S/A': 0.1, 'FK5S/B': 0.047427, 'FK5S/C': 0.024825, 'H3VN/A': -0.009723, 'H3VN/B': 0.068291, 'H3VN/C': -0.011812, 'LW2K/A': -0.009673, 'LW2K/B': -0.033214, 'LW2K/C': -0.0859, 'MR8Y/A': 0.025128, 'MR8Y/B': 0.009166, 'MR8Y/C': 0.017101, 'QX4M/A': -0.017697, 'QX4M/B': 0.010137, 'QX4M/C': -0.027199, 'SA4L/A': -0.002187, 'SA4L/B': 0.022153, 'SA4L/C': -0.022998, 'TJ6D/A': -0.043881, 'TJ6D/B': -0.006531, 'TJ6D/C': 0.057803, 'VG2P/A': 0.061556, 'VG2P/B': 0.007278, 'VG2P/C': -0.056135, 'YD7H/A': -0.090796, 'YD7H/B': -0.007066, 'YD7H/C': -0.084658, 'ZP9C/A': -0.068529, 'ZP9C/B': -0.003729, 'ZP9C/C': 0.044882}
class Dealer:
 def __init__(self,edge=0.01,risk=0.001,signal_gain=2,adaptive=False):
  self.edge=edge;self.risk=risk;self.signal_gain=signal_gain;self.adaptive=adaptive;self.seen=set();self.pending=[];self.learn={};self.flow={};self.last_interval=None
 def _markout(self,c,k):
  prior=PARAMS.get(c+'/'+k,0.)
  sm,n=self.learn.get((c,k),(0.,0));return (100*prior+sm)/(100+n) if self.adaptive else prior
 def _observe(self,orders,market):
  version=market['price_version'];prices=market['prices'];left=[]
  for v,c,k,s,p in self.pending:
   if version-v>=10:
    sm,n=self.learn.get((c,k),(0.,0));self.learn[(c,k)]=(sm+s*(prices[k]-p),n+1)
   else:left.append((v,c,k,s,p))
  self.pending=left
  interval=market['interval_id']
  if interval!=self.last_interval:
   self.flow={k:v*.65 for k,v in self.flow.items()};self.last_interval=interval
  for o in orders:
   oid=o['order_id']
   if oid in self.seen:continue
   self.seen.add(oid);c=o['customer_id'];k=o['product_id'];s=1 if o['side']=='BUY' else -1;self.pending.append((version,c,k,s,prices[k]));self.flow[k]=self.flow.get(k,0.)+s*o['quantity']*self._markout(c,k)
 def quote(self,orders,market,portfolio):
  self._observe(orders,market);p=market['prices'];pos=portfolio['positions'];reserved={k:[0,0] for k in p};out={};ea=pos.get('A',0)+pos.get('C',0);eb=pos.get('B',0)+pos.get('C',0)
  for o in orders:
   k=o['product_id'];q=o['quantity'];s=1 if o['side']=='BUY' else -1;spec=market['products'][k];delta=-s*q;closing=bool(market.get('closing'));long=spec.get('interval_max_long',spec.get('max_long',0));short=spec.get('interval_max_short',spec.get('max_short',0));base=pos.get(k,0)
   side_index=0 if delta>0 else 1;worst=base+reserved[k][side_index]+delta
   if worst>long*.85 or worst< -short*.85:out[o['order_id']]=None;continue
   reserved[k][side_index]+=delta
   # Marginal quadratic risk cost per unit for the dealer's opposite-side fill.
   va=1 if k in ('A','C') else 0;vb=1 if k in ('B','C') else 0
   marginal=self.risk*((ea+va*delta)**2+(eb+vb*delta)**2-ea*ea-eb*eb)/(2*q)
   toxicity=max(-.03,min(.08,self._markout(o['customer_id'],k))) if self.signal_gain else 0.
   edge=max(-.02,min(.20,self.edge+toxicity+marginal))
   # Tight quotes, with only small concessions for risk-reducing customer fills.
   out[o['order_id']]=round_quote(max(.01,p[k]+s*edge),spec['tick_size'],o['side'])
  return out
 def hedge(self,market,portfolio):
  p=market['prices'];pos=portfolio['positions'];closing=bool(market.get('closing'));interval=market['interval_id'];remaining=max(0,10-interval)*5
  # Directional positions use all observed requests, including requests not won.
  targeta=targetb=0
  if not closing and remaining>5:
   targeta=round(max(-8,min(8,self.signal_gain*(self.flow.get('A',0)+.5*self.flow.get('C',0)))))
   targetb=round(max(-8,min(8,self.signal_gain*(self.flow.get('B',0)+.5*self.flow.get('C',0)))))
  gap=p['C']-p['A']-p['B'];expected_gap_move=gap*(1-math.exp(-.1434*max(remaining,2)))
  best=None
  for qc in range(-12,13):
   target={'A':targeta-qc,'B':targetb-qc,'C':qc}
   if any(abs(target[k])>.7*market['products'][k]['max_long'] for k in target):continue
   cost=sum(abs(target[k]-pos.get(k,0))*market['products'][k].get('fee_per_unit',.02) for k in target)
   # Long C gains when negative gap converges; short C gains for positive gap.
   objective=cost+qc*expected_gap_move+.002*qc*qc
   if best is None or objective<best[0]:best=(objective,target)
  if best is None:return []
  result=[]
  for k,target in best[1].items():
   delta=int(round(target-pos.get(k,0)))
   if delta and market['products'][k].get('tradable_against_exchange',True):result.append((k,'BUY' if delta>0 else 'SELL',abs(delta)))
  return result
