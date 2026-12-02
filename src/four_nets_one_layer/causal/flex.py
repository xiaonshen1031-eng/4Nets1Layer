"""DC/EV power allocation with original physical bounds and shared causal schedules."""
from dataclasses import asdict, dataclass
from math import fsum
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .bank import N, require
from .products import SOLVE_CAP
from .control import Physics, Problem, Plan
from .r5_affine_v61 import DC_BUSES, DC_FACTOR, EV_BUSES, Q_DC, Q_EV, ROUTES, HARD_TOL, SERVICE_TOL
from .ac_cuts import DistFlowCuts, DUAL_PAD_MW

Q = .03
MAX_ROUNDS = 6
REPORTING_GAP_MW = 1e-6
STEP_H = .25


@dataclass
class FlexPlan:
    dc: dict
    keys: list
    fractions: list
    pairs: list

    def fraction_table(self, source_signals):
        """Add a released-signal correction at t and undo it at t+1 in the same arrival."""
        extra = {}
        for h,t,x in self.pairs:
            amount = float(np.dot(x, source_signals[t]))
            extra[h,t] = extra.get((h,t),0.) + amount
            extra[h,t+1] = extra.get((h,t+1),0.) - amount
        return extra

    def chronology(self):
        active=[[] for _ in range(N)]
        for h,(s,a,k) in enumerate(self.keys):
            for t in range(a,k):
                active[t].append(h)
        pair_by_slot=[[] for _ in range(N)]
        for h,t,k in self.pairs:
            pair_by_slot[t].append((h,k))
        return active,pair_by_slot

    def allocations(self, arr, x):
        by_slot,pairs=self.chronology()
        extra=self.fraction_table(x)
        result=np.zeros((4,N,N+1))
        min_fraction=0.
        norm_error=0.
        for h,(s,a,k) in enumerate(self.keys):
            decision=np.array(self.fractions[h])+np.array([extra.get((h,t),0.) for t in range(a,k)])
            min_fraction=min(min_fraction,float(decision.min()))
            norm_error=max(norm_error,abs(float(np.sum(decision))-1))
            result[s,a:k,k]+=decision*arr[s,a,k]/STEP_H
        covered = self.covered(arr)
        return result,min_fraction,norm_error,covered

    def covered(self, arr):
        candidates={tuple(a) for a in self.keys}
        return set(map(tuple,np.argwhere(arr>0)))<=candidates


class CohortPhysics(Physics):
    def __init__(self, worlds, forecast, norm, grid):
        super().__init__(worlds,forecast,norm,grid)
        self.arr=np.array([np.asarray(w.inputs.ev_arrival_mwh_by_deadline) for w in worlds])
        self.u=np.array([np.asarray(w.inputs.ev_uncontrolled_baseline_mw).T for w in worlds])
        require(np.max(abs(self.u+self.arr.sum(axis=-1).transpose(0,2,1)/STEP_H-self.ev))<=HARD_TOL,
                "same matched NO_CALL ledger")
        require(np.all(self.arr>=0) and np.all(self.u>=0), "original EV resource domain")

    def evaluate(self, plan):
        dc=Plan(**plan.dc)
        raw=dc.evaluate(self.x)
        d=raw[:,:,:3]
        route=np.zeros((*self.b.shape[:-1],3,3))
        for a,(i,j) in enumerate(ROUTES):
            route[...,i,j]=raw[...,3+a]
        carry=np.concatenate((np.zeros((self.ns,1,3)),d[:,:-1]),axis=1)
        mu=self.b-d+carry+route.sum(axis=-2)-route.sum(axis=-1)
        result=[plan.allocations(arr,x) for arr,x in zip(self.arr,self.x,strict=True)]
        allocation=np.array([a[0] for a in result])
        ev=self.u+allocation.sum(axis=-1).transpose(0,2,1)
        debt=(self.arr-STEP_H*allocation).cumsum(axis=2)
        end=np.array([debt[:, :, k-1, k] for k in range(1,N+1)])
        ev_energy_ok=(all(row[3] for row in result) and np.min(allocation)>=-HARD_TOL
                      and np.min(debt)>=-HARD_TOL and np.max(abs(end))<=HARD_TOL
                      and np.max(abs(debt[:,:,-1,:]))<=HARD_TOL)
        ev_violation = ev>.088+HARD_TOL
        dc_ok=((d>=-HARD_TOL).all(axis=-1)&(route>=-HARD_TOL).all(axis=(-1,-2))&
               ((d+route.sum(axis=-1))<=self.f+HARD_TOL).all(axis=-1)&
               (mu>=-HARD_TOL).all(axis=-1)&(mu<=self.scale+HARD_TOL).all(axis=-1))
        dc_ok[:,-1]&=(abs(d[:,-1])<=HARD_TOL).all(axis=-1)
        inj=self.grid.injection(mu,self.scale,ev,self.wind)
        root=self.grid.certificate(inj)
        ac_ok=self.electric_ok(root)
        h=np.float64(0.16*0.8*(1+1/3))
        heat=3*.04*.8*(1+1/3)+(h*mu/self.scale).sum(axis=-1)
        valid = bool(np.all(dc_ok) and ev_energy_ok and not np.any(ev_violation) and np.all(ac_ok)
                     and np.min(heat)>=0 and np.max(heat)<=3)
        respond=self.ref["lower"]-root["upper"]
        recover=-respond
        a,t=np.unravel_index(np.argmin(respond[:,4:16]),respond[:,4:16].shape)
        b,r=np.unravel_index(np.argmax(recover[:,16:]),recover[:,16:].shape)
        stats={
            "physical_pass":valid,"reference_pass":bool(self.reference_physical),
            "EV_arrival_departure_energy_ok":bool(ev_energy_ok),
            "max_ev_terminal_debt_mwh":float(np.max(abs(debt[:,:,-1,:]))),
            "max_ev_departure_debt_mwh":float(np.max(abs(end))),
            "EV_violations_station_slots": int(np.count_nonzero(ev_violation)),
            "EV_excess_max_MW":float(max(0,ev.max()-.088)),
            "DC_failed_slots":int(np.count_nonzero(~dc_ok)),
            "P33_unverified_slots":int(np.count_nonzero(~ac_ok)),
            "min_voltage_pu":float(root["min_voltage_lower"].min()),
            "max_current_A":float(root["max_current_upper"].max()/self.grid.imax*300),
            "min_response_MW":float(respond[:,4:16].min()),
            "max_rebound_MW":float(recover[:,16:].max()),
            "response_witness":[self.worlds[a].index+1,self.worlds[a].eta,int(t+4)],
            "rebound_witness":[self.worlds[b].index+1,self.worlds[b].eta,int(r+16)],
            "max_Ev_energy_moved_kWh":float(np.max(np.maximum(self.ev-ev,0).sum(axis=(1,2)))*250),
            "max_feedback_EV_pair_fraction":float(max((max(abs(k) for k in gain) for _,_,gain in plan.pairs),default=0.)),
        }
        stats["common_margin_at_30kw"] = min(stats["min_response_MW"]-Q,Q-stats["max_rebound_MW"])
        stats["valid_30kw"] = valid and self.reference_physical and stats["common_margin_at_30kw"]>=-SERVICE_TOL
        return inj,root,stats,ev


class Allocation(Problem):
    """Original C3 rows plus shared fractions tied to each observable arrival cohort."""
    def __init__(self,p,mode,feedback):
        super().__init__(p,"E_DOWN_180",fixed=(mode!="capacity"),feedback=feedback)
        original = self.bounds[self.objective]
        self.mode=mode
        if mode=="recover":
            self.bounds[self.objective]=(-Q,0.)
        if mode=="ev_only":
            self.bounds[self.objective]=(0.,0.)
            for i in self.x0.flat:
                self.bounds[i]=(0.,0.)
        self.eq, self.eq_rhs = [],[]
        self.keys=[tuple(map(int,k)) for k in np.argwhere(p.arr.max(axis=0)>0)]
        require(all(0<=a<k<=N for _,a,k in self.keys), "original observed departure times")
        self.fractions={}
        self.pairs={}
        self.cost={}
        book = [[[] for _ in range(N)] for _ in range(4)]
        for h,(s,a,k) in enumerate(self.keys):
            normalization=[]
            for t in range(a,k):
                v=self.fractions[h,t]=self.var(0.,1.)
                self.cost[v]=float(p.arr[:,s,a,k].mean())*(t-a)/.25
                book[s][t].append(h)
                normalization.append((v,1.))
            self.eql(normalization,1.)

        # One deterministic, already-connected original arrival cohort per station/adjacent pair.
        if feedback:
            for s in range(4):
                for t in range(1,N-1):
                    eligible=[h for h in book[s][t] if self.keys[h][1]<t and self.keys[h][2]>t+1]
                    if eligible:
                        h=max(eligible,key=lambda j:(self.keys[j][2],-self.keys[j][1],-j))
                        self.pairs[h,t]=[self.var(-1.,1.) for _ in range(2)]

        self.charge=np.empty((p.ns,N,4),dtype=int)
        for w in range(p.ns):
            for t in range(N):
                for s in range(4):
                    power=self.charge[w,t,s]=self.var(0.,.088)
                    terms=[(power,1.)]
                    for h in book[s][t]:
                        tier=[(self.fractions[h,t],1.)]
                        for tt,sign in ((t,1),(t-1,-1)):
                            if (h,tt) in self.pairs:
                                tier.extend((k,sign*p.x[w,tt,i]) for i,k in enumerate(self.pairs[h,tt]))
                        if len(tier)>1:
                            self.le(self.mul(tier,-1),0.)
                        station,a,k=self.keys[h]
                        terms.extend(self.mul(tier,-p.arr[w,station,a,k]/STEP_H))
                    self.eql(terms,p.u[w,t,s])

    def eql(self,t,rhs):
        self.eq.append(tuple(t))
        self.eq_rhs.append(float(rhs))

    def cut(self,injection):
        p=self.p
        cut=DistFlowCuts(p.grid).support(injection)
        grad=(DC_FACTOR*cut.p[...,DC_BUSES]+Q_DC*cut.q[...,DC_BUSES])/p.grid.base
        ev_grad=(cut.p[...,EV_BUSES]+Q_EV*cut.q[...,EV_BUSES])/p.grid.base
        base=cut.at(p.in_ref)
        for w in range(p.ns):
            for t in range(4,N):
                terms=[z for i,term in enumerate(self.terms[w*N+t]) for z in self.mul(term,grad[w,t,i])]
                terms.extend((self.charge[w,t,s],ev_grad[w,t,s]) for s in range(4))
                rhs=float(p.ref["upper"][w,t]-base[w,t]+np.dot(ev_grad[w,t],p.ev[w,t]))
                if self.mode=="capacity":
                    terms.append((self.objective,1. if t<16 else -1.))
                elif self.mode=="fixed":
                    terms.append((self.objective,1.))
                    rhs+=-Q if t<16 else Q
                elif self.mode=="recover":
                    if t<16:
                        rhs-=Q
                    else:
                        terms.append((self.objective,1.))
                self.le(terms,rhs)

    def matrix(self,terms):
        ii,jj,aa=[],[],[]
        for i, row in enumerate(terms):
            for j,a in row:
                if a:
                    ii.append(i); jj.append(j); aa.append(a)
        return coo_matrix((aa,(ii,jj)),shape=(len(terms),len(self.bounds))).tocsr()

    def solve_once(self, remaining):
        A,E=self.matrix(self.a),self.matrix(self.eq)
        b,rhs=np.asarray(self.b),np.asarray(self.eq_rhs)
        c=np.zeros(len(self.bounds))
        if self.mode=="ev_only":
            for j,x in self.cost.items():
                c[j]=x
        else:
            c[self.objective]=-1.
        z=linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=rhs,bounds=self.bounds,method="highs-ds",
                  options={"time_limit":remaining,"primal_feasibility_tolerance":1e-9,
                           "dual_feasibility_tolerance":1e-9})
        info={"solver_status":int(z.status),"message":z.message,"columns":len(c),
              "inequalities":A.shape[0],"equalities":E.shape[0]}
        if z.status!=0:
            return None, info
        y=np.minimum(np.asarray(z.ineqlin.marginals),0.)
        zz=np.asarray(z.eqlin.marginals)
        residual=c-A.T@y-E.T@zz
        lo,hi=np.array(self.bounds).T
        bound=-fsum(y*b)-fsum(zz*rhs)-fsum(np.minimum(residual*lo,residual*hi))+DUAL_PAD_MW
        K=np.zeros((N,9,2))
        indices=self.k>=0
        K[indices]=z.x[self.k[indices]]
        d=asdict(Plan(z.x[self.x0].tolist(),K.tolist()))
        plan=FlexPlan(d,[list(k) for k in self.keys],
                      [[float(z.x[self.fractions[h,t]]) for t in range(a,k)] for h,(s,a,k) in enumerate(self.keys)],
                      [[h,t,[float(z.x[k]) for k in gains]] for (h,t),gains in self.pairs.items()])
        info.update({"outer_upper":float(bound),
                     "LP_primal":float(z.x[self.objective]),"max_primal_inequality":float((A@z.x-b).max()),
                     "max_primal_equality":float(abs(E@z.x-rhs).max())})
        return plan,info


def solve(p,mode,feedback,end=None,initial=None):
    if mode!="ev_only" and not p.reference_physical:
        return None,{"status":"INVALID_MATCHED_REFERENCE","upper":None,"lower":None,"rounds":[]}
    start=perf_counter()
    end=end if end is not None else start+SOLVE_CAP
    lp=Allocation(p,mode,feedback)
    if mode!="ev_only":
        lp.cut(p.in_ref)
    best=None
    lv=uv=None
    facts=None

    def evaluate(plan):
        inj,_,st,_=p.evaluate(plan)
        if mode=="ev_only":
            v=0. if st["physical_pass"] else None
        elif mode=="fixed":
            v=st["common_margin_at_30kw"] if st["physical_pass"] else None
        elif mode=="recover":
            v=-max(0.,st["max_rebound_MW"]) if st["valid_30kw"] else None
        else:
            cap=st["min_response_MW"]
            v=cap if st["physical_pass"] and cap>=max(0.,st["max_rebound_MW"]) else None
        return inj, st, v

    if initial is not None:
        ij, info, point=evaluate(initial)
        lp.cut(ij)
        if point is not None:
            best, facts, lv=initial, info, point
    trace=[]
    for _ in range(MAX_ROUNDS):
        room=end-perf_counter()
        if room<=0:
            break
        plan, r=lp.solve_once(room)
        trace.append(r)
        if plan is None:
            break
        if mode!="ev_only":
            uv=r["outer_upper"] if uv is None else min(uv,r["outer_upper"])
        inj,st,val=evaluate(plan)
        r["original_physics"]=st
        if val is not None and (lv is None or val>lv):
            best,facts,lv=plan,st,val
        if (mode=="ev_only" or
            mode=="fixed" and ((uv is not None and uv < -SERVICE_TOL) or (facts is not None and facts["valid_30kw"])) or
            mode in ("capacity","recover") and lv is not None and uv is not None and uv-lv<=REPORTING_GAP_MW):
            break
        lp.cut(inj)
    if mode=="capacity" and lv is None:
        lv=0.  # Traceable zero from the original feasible matched baseline.
    if mode=="fixed":
        status=("PHYSICAL_FIXED_PASS" if facts and facts["valid_30kw"] else
                "PROVED_EXCLUDED" if uv is not None and uv < -SERVICE_TOL else "UNKNOWN")
    elif mode=="recover":
        status="OPT_BOUND" if lv is not None and uv is not None and uv-lv<=REPORTING_GAP_MW else "UNKNOWN_RECOVERY_OPTIMUM"
    elif mode=="ev_only":
        status="EV_PHYSICAL_PASS" if facts is not None else "UNKNOWN"
    else:
        status="INTERVAL" if uv is not None else "PARTIAL"
    return best,{"status":status,"lower":lv,"upper":uv,"witness":facts,"rounds":trace,
                 "elapsed_seconds":perf_counter()-start,"remaining_seconds":max(0.,end-perf_counter())}
