"""Scientific kernels. No fake native solver. scipy required for statistical/LP utilities."""
from __future__ import annotations
import math, hashlib, json
from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy.stats import beta, binom, norm

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def seed(role,*parts):
    return int(digest(['JournalA_C1C3_20261124_registered_v1',role,*parts])[:16],16)

def interval(v):
    if v is None: return None
    if len(v)!=2: raise ValueError('interval shape')
    a,b=map(float,v)
    if not (math.isfinite(a) and math.isfinite(b) and a<=b): raise ValueError('invalid interval')
    return a,b

def factorial(bounds):
    """All intervals must cover globally optimal capacity in identical units and physical reference."""
    b={k:interval(bounds[k]) for k in ('C0E0','C1E0','C0E1','C1E1')}
    if any(v is None for v in b.values()): return {'status':'UNKNOWN_MISSING_BOUND'}
    def subtract(a,c): return [a[0]-c[1],a[1]-c[0]]
    x,y,z,w=(b[k] for k in ('C0E0','C1E0','C0E1','C1E1'))
    g=[w[0]-y[1]-z[1]+x[0],w[1]-y[0]-z[0]+x[1]]
    nesting = any(a[0]>b_[1] for a,b_ in [(x,y),(x,z),(y,w),(z,w)])
    return {'status':'BOUND_CONTRADICTION' if nesting else 'OK','interaction':g,'C_given_E':subtract(w,z),'E_given_C':subtract(w,y),'C_only':subtract(y,x),'E_only':subtract(z,x),'joint':subtract(w,x)}

def cp_upper(k,n,delta):
    if not 0<delta<1 or not 0<=k<=n or int(k)!=k or int(n)!=n: raise ValueError('CP arguments')
    if not n or k==n: return 1.
    return float(beta.ppf(1-delta,k+1,n-k))

def cp_lower(k,n,delta):
    if not 0<delta<1 or not 0<=k<=n or int(k)!=k or int(n)!=n: raise ValueError('CP arguments')
    if not n or k==0:return 0.
    return float(beta.ppf(delta,k,n-k+1))

def label_bounds(x):
    # 1=violation, 0=no violation, None=unresolved. Explicitly preserve missingness.
    if x is None:return 0,1
    if x not in (0,1): raise ValueError('binary label required')
    return int(x),int(x)

def risk_transfer(source,paired,delta_family=0.05,K=4):
    """Source bank and paired bank disjoint iid (source marginal identical).
    Paired = [(source_label,target_label)] from same public context, weather, latent user,
    same TARGET policy and target mean. Candidate roster frozen. No conditional-per-context claim.
    Equal per-method family confidence for K fixed candidates; separately split
    error budget for min-of-both selection.
    """
    if not source or not paired or K<1: raise ValueError('nonempty fixed independent banks required')
    d=delta_family/(3*K)
    dd=delta_family/K
    s=[label_bounds(x) for x in source]; p=[(label_bounds(a),label_bounds(b)) for a,b in paired]
    n=len(s);m=len(p)
    ks=sum(b for a,b in s); k1=sum(b[1] for a,b in p)
    # worst completion for 0->1; best (lower) count for 1->0
    k01=sum((1-a[0])*b[1] for a,b in p);k10=sum(a[0]*(1-b[1]) for a,b in p)
    u0=cp_upper(ks,n,d); u01=cp_upper(k01,m,d);l10=cp_lower(k10,m,d)
    ud=cp_upper(k1,m,dd); ut=min(1.,max(0.,u0+u01-l10))
    # Different methods each get the SAME family error budget. If selecting the
    # tighter of both, use a joint allocation instead.
    joint_d=delta_family/(6*K); joint_direct=cp_upper(k1,m,delta_family/(2*K))
    joint_transfer=min(1.,max(0.,cp_upper(ks,n,joint_d)+cp_upper(k01,m,joint_d)-cp_lower(k10,m,joint_d)))
    return dict(n_source=n,n_pair=m,source_failure_upper_count=ks,target_failure_upper_count=k1,discordance01_upper_count=k01,discordance10_lower_count=k10,delta_component=d,delta_direct=dd,U_old=u0,U01=u01,L10=l10,U_direct=ud,U_transfer=ut,U_joint_min=min(joint_direct,joint_transfer),unknown_source=sum(x is None for x in source),unknown_pairs=sum(a is None or b is None for a,b in paired))

def risk_audit(selected_labels,unresolved_selection,delta):
    """Sensitivity upper bound over all completions, NOT a rewrite of previous formal verdict."""
    if int(unresolved_selection)!=unresolved_selection or unresolved_selection<0: raise ValueError('unknown count')
    n=len(selected_labels); f=sum(label_bounds(x)[1] for x in selected_labels); u=int(unresolved_selection)
    return dict(known_selected=n,known_or_missing_label_failure_upper=f,unknown_selection=u,upper_worst_completion=cp_upper(f+u,n+u,delta))

def zero_fail_min(alpha,delta): return math.ceil(math.log(delta)/math.log1p(-alpha))
def audit_roster_size(n_selected,p_lower,prob=0.95,max_n=1000000):
    if not 0<p_lower<=1 or not 0<prob<1 or n_selected<1: return None
    lo=n_selected;hi=lo
    while hi<max_n and binom.sf(n_selected-1,hi,p_lower)<prob: hi=min(max_n,2*hi)
    if binom.sf(n_selected-1,hi,p_lower)<prob:return None
    while lo<hi:
        mid=(lo+hi)//2
        if binom.sf(n_selected-1,mid,p_lower)>=prob:hi=mid
        else:lo=mid+1
    return lo

def capacity_interval(status,q,menu):
    """Unconditional successfully fulfilled contracted capacity, not conditional success.
    Known noncall or known service failure = 0; unknown remains interval.
    """
    if q is not None and q not in menu:raise ValueError('unregistered product')
    if status=='COMPLETE_SUCCESS':
        if q is None or q<=0:raise ValueError('success requires positive selected q')
        return q,q
    if status=='FIXED_PLAN_REJECT':
        if q is None or q<=0:raise ValueError('fixed rejection requires registered q')
        return 0.,0.
    if status=='NO_CALL':
        if q!=0:raise ValueError('NO_CALL requires q=0')
        return 0.,0.
    if status=='SERVICE_FAIL':
        if q is None or q<=0:raise ValueError('failure requires positive q')
        return 0.,0.
    if status in ('UNKNOWN','REFERENCE_INVALID','STAT_UNQUALIFIED','NOT_RUN'):
        return 0.,float(max(menu) if q is None else q)
    raise ValueError('bad status')

def paired_bounds(a,b,delta=.05,seed_id=123,reps=10000):
    if len(a)!=len(b) or not len(a):raise ValueError('matched nonempty events only')
    A=np.asarray(a,float);B=np.asarray(b,float)
    if A.shape!=(len(a),2) or B.shape!=A.shape or not np.isfinite(A).all() or not np.isfinite(B).all() or np.any(A[:,0]>A[:,1]) or np.any(B[:,0]>B[:,1]):raise ValueError('intervals')
    dl=A[:,0]-B[:,1];du=A[:,1]-B[:,0]
    rng=np.random.default_rng(seed_id);lo=[];hi=[]
    for _ in range(reps):
        ix=rng.integers(0,len(dl),len(dl));lo.append(dl[ix].mean());hi.append(du[ix].mean())
    return dict(n=len(dl),mean_difference_lower=float(dl.mean()),mean_difference_upper=float(du.mean()),approx_bootstrap_lower=float(np.quantile(lo,delta/2)),approx_bootstrap_upper=float(np.quantile(hi,1-delta/2)),n_strictly_positive=int((dl>0).sum()),n_strictly_negative=int((du<0).sum()),n_unresolved_or_tied=int(((dl<=0)&(du>=0)).sum()),interval_inference='event-level paired percentile bootstrap; approximate; no claim for dependent events')

def sample_size_plan(differences,mde,delta=.05,power=.8,allowed=(60,120)):
    a=np.asarray(differences,float)
    if len(a)<2 or not np.isfinite(a).all() or mde<=0:raise ValueError('valid development differences required')
    # planning approximation, cannot replace formal CI; uses predeclared MDE, not observed mean.
    s=float(a.std(ddof=1));n=math.ceil(((norm.ppf(1-delta/2)+norm.ppf(power))*s/mde)**2)
    return dict(sd_dev=s,MDE=mde,approx_required=n,N=next((k for k in allowed if k>=n),max(allowed)),potentially_underpowered=n>max(allowed))

@dataclass
class Solve:
    status:str # OPTIMAL/FEASIBLE/INFEASIBLE_CERT/UNKNOWN
    policy:object=None
    upper:float|None=None # valid upper for MAXIMIZATION of original objective (incl relaxation)
@dataclass
class Check:
    status:str # PASS/VIOLATION/UNKNOWN
    violating:tuple=()
    lower:float|None=None # feasible lower objective after FULL validation

def constraint_generation(full_ids,initial_ids,solve:Callable,check:Callable,max_iter=8,gap_tol=1e-6):
    """Full policy coordinate space and same objective for every subset; check ALL constraints,
    histories and modes. Caller must supply certified native solve/check, not sampled validators.
    No guarantee outside exact registered support. Unknown is never success.
    """
    full=tuple(full_ids);allset=set(full);active=set(initial_ids)
    if not full or len(allset)!=len(full) or not active or not active<=allset or max_iter<1:raise ValueError('support registry')
    logs=[];upper=None
    for iteration in range(max_iter):
        s=solve(tuple(i for i in full if i in active))
        if s.upper is not None:
            if not math.isfinite(s.upper):raise ValueError('nonfinite upper')
            upper=s.upper if upper is None else min(upper,s.upper)
        row={'iteration':iteration,'active_count':len(active),'solve_status':s.status,'upper':upper};logs.append(row)
        if s.status=='INFEASIBLE_CERT':return dict(status='INFEASIBLE_CERT',logs=logs,upper=upper)
        if s.status not in ('OPTIMAL','FEASIBLE') or s.policy is None:return dict(status='UNKNOWN',logs=logs,upper=upper)
        c=check(s.policy,full);row['check_status']=c.status;row['full_count']=len(full);row['violating']=list(c.violating)
        if c.status=='PASS':
            if c.violating or c.lower is None or not math.isfinite(c.lower):raise ValueError('invalid full pass')
            if upper is not None and c.lower>upper+gap_tol:raise ValueError('inconsistent certified bounds')
            return dict(status='FULL_FEASIBLE',policy=s.policy,lower=c.lower,upper=upper,optimality_established=upper is not None and upper-c.lower<=gap_tol,logs=logs)
        if c.status!='VIOLATION':return dict(status='UNKNOWN',logs=logs,upper=upper)
        new=set(c.violating)
        if not new or not new<=allset or not(new-active):return dict(status='UNKNOWN_VALIDATION_CONFLICT',logs=logs,upper=upper)
        active|=new
    return dict(status='UNKNOWN_ITERATION_LIMIT',logs=logs,upper=upper)

def reuse_suffix(policy,full_ids,check,expected_q,expected_state_hash,expected_modes_hash):
    """Checks all current support at actual state; policy metadata must reflect validated rebase,
    not future truth. Feasibility alone is not a claim of current optimality."""
    if not full_ids or policy.get('q')!=expected_q or policy.get('state_hash')!=expected_state_hash or policy.get('modes_hash')!=expected_modes_hash:return False
    c=check(policy,tuple(full_ids));return c.status=='PASS' and not c.violating and c.lower is not None and math.isfinite(c.lower)
