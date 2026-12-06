"""Frozen clock-specific behavior atoms used by the TRAIN forecast."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from .bank import Bank, js, require
from .products import IT_HEAT, thermal_ceiling
from .transport import Behavior, World, enact


CONTEXT_CLOCKS = (0,24,48,72)


TIER_HEAT_SPLIT = .33


class Inputs:
    def __init__(self, data_root="data"):
        data = Path(data_root)
        self.protocol = js(data.parent / "configs/transport_response.json")
        self.bank = Bank(data)
        self.model = Behavior(self.protocol, data)
        self.norm = float(self.bank.flex_scale.sum())
        self.scale = np.array(self.bank.rows[0]["compute_scale_gpu_h"])
        self.anchor = {clock:next(i for i,r in enumerate(self.bank.rows) if r["clock"]==clock and i+1!=SKIP)
                       for clock in CONTEXT_CLOCKS}
        self.atoms = {}
        for clock,i in self.anchor.items():
            for key,policy,eta in (("OLD","zero",14.),("ETA12","rebate",12.),("ETA16","rebate",16.)):
                w,_=enact(self.bank,self.model,i,policy,eta)
                arr=np.array(w.inputs.ev_arrival_mwh_by_deadline)
                arr[:,:,0]=.25*np.array(w.inputs.ev_uncontrolled_baseline_mw)
                self.atoms[clock,key]=arr
            self.atoms[clock,"MEAN"]=(self.atoms[clock,"ETA12"]+self.atoms[clock,"ETA16"])/2
        self.behavior_scale=max(float(self.atoms[c,"OLD"].sum()) for c in CONTEXT_CLOCKS)
        self.heat_upper=thermal_ceiling(self.bank.offered,self.bank.flex,self.scale).min(axis=1)

    def clock(self,i):
        return self.bank.rows[i]["clock"]

    def world(self,i,key,event_id=None):
        c=self.clock(i)
        src=self.bank.inputs(i,event_id or self.bank.rows[i]["source_id"])
        arr=self.atoms[c,key].copy()
        total,rigid=arr.sum(axis=-1)/.25,arr[:,:,0]/.25
        energy=arr.sum(axis=(1,2)); p=energy/energy.sum()
        arr[:,:,0]=0.
        inp=replace(src,ev_arrival_mwh_by_deadline=arr.tolist(),ev_uncontrolled_baseline_mw=rigid.tolist(),
                    ev_baseline_mw=total.tolist(),behavior_station_probabilities=p.tolist(),
                    behavior_flow_conservation_error=float(abs(p.sum()-1)))
        eta={"OLD":14., "MEAN":14., "ETA12":12., "ETA16":16.}[key]
        return World(i,key,eta,inp,self.bank.values[i,1:].copy())

    def score(self,clock,key,center):
        return float(abs(self.atoms[clock,key]-self.atoms[clock,center]).sum()/self.behavior_scale)

    def notice(self,pair):
        a,b=pair
        clock=self.clock(a)
        require(self.clock(b)==clock,"different UTC notice clock")
        offered=self.bank.offered[list(pair)].mean(axis=0)
        heat_reference=IT_HEAT*(.12+offered[4:16]@(.16/self.scale))
        ledger=self.atoms[clock,"MEAN"]
        ev_load=ledger.sum(axis=-1)/.25
        ev_per_slot=[ledger[:,t,t+2:].sum()/.25 for t in range(4,16)]
        heat_ceiling=min(self.heat_upper[a],self.heat_upper[b])
        return {"clock":clock,"representative_group":"H_POSSIBLE" if heat_ceiling>=TIER_HEAT_SPLIT else "H_LOW",
                "heat_source_necessary_upper_kwth":float(1000*heat_ceiling),
                "notice_predicted_min_baseline_heat_kwth":float(1000*heat_reference.min()),
                "notice_mean_compute_gpu_h":float(offered[4:16].sum(axis=-1).mean()),
                "EV_min_response_shiftable_arrival_kw":1000*float(min(ev_per_slot)),
                "EV_response_mean_shiftable_arrival_kw":1000*float(np.mean(ev_per_slot)),
                "EV_recovery_gross_station_slack_kwh":float(250*(.088-ev_load[:,16:]).sum())}


SKIP = 20
