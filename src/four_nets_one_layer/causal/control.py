"""Original-physics DC capacity and fixed-tier robust LP on the frozen pilot support."""
from dataclasses import dataclass
from math import fsum
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .bank import N, require
from .products import FIXED_TIERS, SOLVE_CAP
from .r5_affine_v61 import (
    DC_BUSES, DC_FACTOR, ELECTRIC, HEAT, IT_HEAT, Q_DC, ROUTES, RadialGrid, SERVICE_TOL, HARD_TOL,
)
from .ac_cuts import DistFlowCuts, DUAL_PAD_MW

GROUP = (12, 16)
REC = slice(16, 28)
RES = slice(4, 16)
MAX_CUTS = 6


def public_features(w, norm):
    renewable = np.array([sum(z[k] for k in ("pv_ac_mw","wt1_mw","wt2_mw")) for z in w.inputs.weather])
    return np.column_stack((w.features[:,6:9].sum(axis=1)/norm, renewable/.78))


def released(world, forecast, norm):
    live = public_features(world, norm)
    return np.row_stack((np.zeros(2), live[:-1] - forecast[:-1]))


@dataclass
class Plan:
    nominal: list
    gains: list

    def evaluate(self, signal):
        return np.asarray(self.nominal) + np.einsum("tij,...tj->...ti", self.gains, signal)

    def act(self, slot, signal):
        cmd = np.asarray(self.nominal[slot]) + np.asarray(self.gains[slot]) @ signal
        d = cmd[:3]
        m = np.zeros((3,3))
        for a, (i,j) in enumerate(ROUTES):
            m[i,j] = cmd[3+a]
        return d,m,cmd-np.asarray(self.nominal[slot])


class Physics:
    def __init__(self, worlds, forecast, norm, grid):
        self.worlds = worlds
        self.grid = grid
        self.x = np.array([released(w, forecast, norm) for w in worlds])
        self.b = np.array([np.asarray(w.inputs.compute_baseline_work_gpu_h).T for w in worlds])
        self.f = np.array([np.asarray(w.inputs.compute_flexible_work_gpu_h).T for w in worlds])
        self.scale = np.asarray(worlds[0].inputs.compute_scale_gpu_h)
        self.ev = np.array([np.asarray(w.inputs.ev_baseline_mw).T for w in worlds])
        self.wind = np.array([[[v[k] for k in ("wt1_mw","wt2_mw","pv_ac_mw")] for v in w.inputs.weather] for w in worlds])
        self.ns = len(worlds)
        self.h_ref = IT_HEAT * (.04+.16*self.b/self.scale).sum(axis=-1)
        self.in_ref = grid.injection(self.b, self.scale, self.ev, self.wind)
        self.ref = grid.certificate(self.in_ref)
        require(np.min(self.b-self.f) >= -HARD_TOL, "frozen nonnegative rigid input")
        self.reference_physical = (np.all(self.electric_ok(self.ref)) and not np.any(self.b-self.scale > HARD_TOL)
                                   and not np.any(self.ev-.088 > HARD_TOL))

    def electric_ok(self, ac):
        return (ac["contraction"] & (ac["min_voltage_lower"]>=.95) &
                (ac["max_voltage_upper"]<=1.05) & (ac["max_current_upper"]<=self.grid.imax))

    def fixed(self, plan):
        raw = plan.evaluate(self.x)
        d = raw[..., :3]
        m = np.zeros((*self.b.shape[:-1],3,3))
        for r,(i,j) in enumerate(ROUTES):
            m[...,i,j] = raw[...,3+r]
        d0 = np.concatenate((np.zeros((len(d),1,3)), d[:,:-1]), axis=1)
        mu = self.b - d+d0+m.sum(axis=-2)-m.sum(axis=-1)
        ctrl_ok = ((d >= -HARD_TOL).all(axis=-1) & (m>=-HARD_TOL).all(axis=(-1,-2)) &
                   (d+m.sum(axis=-1)<=self.f+HARD_TOL).all(axis=-1) &
                   (mu>=-HARD_TOL).all(axis=-1) & (mu<=self.scale+HARD_TOL).all(axis=-1))
        ctrl_ok[:,-1] &= (abs(d[:,-1])<=HARD_TOL).all(axis=-1)
        s = self.grid.injection(mu, self.scale, self.ev, self.wind)
        ac = self.grid.certificate(s)
        ev_ok = (self.ev<=.088+HARD_TOL).all(axis=-1)
        heat = IT_HEAT * (.04+.16*mu/self.scale).sum(axis=-1)
        # H23 transport, heat demand, fixed loss and server modes are common;
        # admissible 0<=mu<=scale gives 0.128<=Q_DH<=0.64 MWth < 3 MWth.
        state_ok = ctrl_ok & self.electric_ok(ac) & ev_ok & (heat>=0) & (heat<=3.0)
        return s, ac, heat, state_ok, ctrl_ok, ev_ok

    def check(self, plan, family, q=None):
        s, ac, heat, state_ok, compute_ok, ev_ok = self.fixed(plan)
        if family == ELECTRIC:
            delivered = self.ref["lower"] - ac["upper"]
            rebound = ac["upper"] - self.ref["lower"]
        else:
            delivered, rebound = heat, self.h_ref-heat
        n = [int(x) for x in delivered[:,RES].shape]
        j,t = np.unravel_index(np.argmin(delivered[:,RES]), n)
        lower = float(delivered[j,4+t])
        k,u = np.unravel_index(np.argmax(rebound[:,REC]), n)
        upper_rebound = float(rebound[k,16+u])
        data = {"physical": bool(np.all(state_ok)), "prechecked_reference": bool(self.reference_physical),
                "min_delivery": lower, "max_rebound": upper_rebound,
                "delivery_witness": [self.worlds[j].index+1, self.worlds[j].eta, int(t)+4],
                "rebound_witness": [self.worlds[k].index+1, self.worlds[k].eta, int(u)+16],
                "min_voltage_pu":float(ac["min_voltage_lower"].min()),
                "max_current_A":float(ac["max_current_upper"].max()/self.grid.imax*300),
                "compute_failure_slots": int(np.count_nonzero(~compute_ok)),
                "EV_station_failure_slots": int(np.count_nonzero(~ev_ok)),
                "P33_limit_or_certificate_failure_slots": int(np.count_nonzero(~self.electric_ok(ac)))}
        if q is None:
            data["feasible_capacity_lower"] = (lower if data["physical"] and self.reference_physical
                                                and lower >= max(0,upper_rebound) else None)
        else:
            data["margin"] = min(lower-q, q-upper_rebound)
            data["service_pass"] = (data["physical"] and self.reference_physical and data["margin"] >= -SERVICE_TOL)
        return s, ac, data


class Problem:
    def __init__(self, p, family, fixed, feedback):
        self.p, self.family, self.fixed = p,family,fixed
        self.a, self.b, self.bounds = [],[],[]
        self.x0 = np.empty((N,9),dtype=int)
        self.k = np.full((N,9,2),-1,dtype=int)
        self.terms = []
        for t in range(N):
            for a, origin in enumerate((*range(3),*(i for i,j in ROUTES))):
                terminal = (t==27 and a<3)
                bmax = p.f[:,t,origin].max() + p.scale[origin]*abs(p.x[:,t]).max(axis=0).sum()
                self.x0[t,a] = self.var(0, 0 if terminal else bmax)
                if feedback and t and not terminal:
                    for k in range(2):
                        self.k[t,a,k] = self.var(-p.scale[origin],p.scale[origin])
        self.objective = self.var(-20 if fixed else 0, 20)
        for w in range(p.ns):
            for t in range(N):
                def act(tt, idx):
                    out = [(self.x0[tt,idx],1.)]
                    for f in range(2):
                        if self.k[tt,idx,f]>=0:
                            out.append((self.k[tt,idx,f],p.x[w,tt,f]))
                    return out
                action = [act(t,h) for h in range(9)]
                for a in action:
                    self.le(self.mul(a,-1),0)
                dt = []
                for j in range(3):
                    outgoing = [z for idx,(i,k) in enumerate(ROUTES) if i==j for z in action[3+idx]]
                    incoming = [z for idx,(i,k) in enumerate(ROUTES) if k==j for z in action[3+idx]]
                    self.le(outgoing+action[j],p.f[w,t,j])
                    carry = act(t-1,j) if t else []
                    support = incoming+self.mul(outgoing+action[j],-1)+carry
                    self.le(support,p.scale[j]-p.b[w,t,j])
                    dt.append(self.mul(support,.16/p.scale[j]))
                self.terms.append(dt)
        if family==HEAT:
            for w in range(p.ns):
                for t in range(4,28):
                    linear = [z for a in self.terms[w*N+t] for z in self.mul(a,-IT_HEAT)]
                    if fixed:
                        rhs = p.h_ref[w,t]-FIXED_TIERS[family] if t<16 else FIXED_TIERS[family]
                        sign = 1
                    else:
                        rhs = p.h_ref[w,t] if t<16 else 0
                        sign = 1 if t<16 else -1
                    self.le(linear+[(self.objective,sign)],rhs)

    def var(self, a,b):
        i = len(self.bounds)
        self.bounds.append((a,b))
        return i

    @staticmethod
    def mul(row,a):
        return [(i,c*a) for i,c in row]

    def le(self,row,rhs):
        self.a.append(tuple(row))
        self.b.append(rhs)

    def cut(self, injection):
        p = self.p
        cuts = DistFlowCuts(p.grid).support(injection)
        grad = ((DC_FACTOR*cuts.p[...,DC_BUSES]+Q_DC*cuts.q[...,DC_BUSES])/p.grid.base)
        base = cuts.at(p.in_ref)
        for w in range(p.ns):
            for t in range(4,28):
                row = [z for i,coord in enumerate(self.terms[w*N+t]) for z in self.mul(coord,grad[w,t,i])]
                rhs = p.ref["upper"][w,t]-base[w,t]
                sign = 1 if t<16 else -1
                if self.fixed:
                    rhs -= sign*FIXED_TIERS[self.family]
                    sign = 1
                self.le(row+[(self.objective,sign)], rhs)

    def optimise(self, remaining):
        rows,cols,vals = [],[],[]
        for i,row in enumerate(self.a):
            for col,v in row:
                if v:
                    rows.append(i); cols.append(col); vals.append(v)
        A = coo_matrix((vals,(rows,cols)),shape=(len(self.a),len(self.bounds))).tocsr()
        b = np.asarray(self.b)
        c = np.zeros(len(self.bounds))
        c[self.objective]=-1.
        z = linprog(c,A_ub=A,b_ub=b,bounds=self.bounds,method="highs-ds",
                    options={"time_limit":remaining,"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
        if z.status:
            return None, {"solver_status": int(z.status),"message": z.message, "rows": len(b)}
        lam = np.minimum(np.asarray(z.ineqlin.marginals),0)
        correction = c - A.T @ lam
        lo,hi = np.asarray(self.bounds).T
        upper = -fsum(lam*b)-fsum(np.minimum(correction*lo,correction*hi))+DUAL_PAD_MW
        K = np.zeros((N,9,2))
        ii = self.k >= 0
        K[ii] = z.x[self.k[ii]]
        plan=Plan(z.x[self.x0].tolist(),K.tolist())
        return plan,{"solver_status":0,"outer_upper":upper,"row_max_residual":float(np.max(A@z.x-b)),"rows":len(b)}


def synth(p,family,fixed,feedback):
    if not p.reference_physical:
        return None, {"status":"MATCHED_REFERENCE_PHYSICAL_FAILURE","lower":None,"upper":None,"iterations":[]}
    begin = perf_counter()
    model = Problem(p,family,fixed,feedback)
    if family==ELECTRIC:
        model.cut(p.in_ref)
    hi,lo,plan,validation = None,None,None,None
    receipts=[]
    q=FIXED_TIERS[family] if fixed else None
    for _ in range(MAX_CUTS):
        remaining = SOLVE_CAP-(perf_counter()-begin)
        if remaining<=0:
            break
        prop, cert = model.optimise(remaining)
        receipts.append(cert)
        if prop is None:
            break
        hi = cert["outer_upper"] if hi is None else min(hi,cert["outer_upper"])
        injection, _, val = p.check(prop,family,q)
        cert["original_evaluation"] = val
        cand = val["margin"] if fixed and val["physical"] else val.get("feasible_capacity_lower")
        if cand is not None and (lo is None or cand>lo):
            lo,plan,validation = cand,prop,val
        if family==HEAT or (fixed and (hi < -SERVICE_TOL or (lo is not None and lo>=-SERVICE_TOL))) or (
            not fixed and lo is not None and hi-lo<=1e-6):
            break
        model.cut(injection)
    # The coherent baseline witnesses 0 for electrical continuous capacity.
    if not fixed and family==ELECTRIC and lo is None:
        lo=0.
    state = "BOUNDED"
    if fixed:
        state = ("POSITIVE_PROVED" if validation and validation["service_pass"] else
                 "FIXED_TIER_EXCLUDED" if hi is not None and hi < -SERVICE_TOL else "UNKNOWN")
    return plan,{"status":state,"lower":lo,"upper":hi,"witness_check":validation,
                 "iterations":receipts,"elapsed_seconds":perf_counter()-begin,
                 "feedback_allowed":feedback,"q_fixed":q}
