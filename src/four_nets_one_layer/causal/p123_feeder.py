"""Original IEEE123 phased feeder entry for the later P33/P123 comparison."""
from pathlib import Path

import numpy as np
import opendssdirect as dss
import yaml

from .bank import record
from .r5_affine_v61 import DC_FACTOR, Q_DC, Q_EV, IT_HEAT

RENEWABLE_FIELDS=("wt1_mw","wt2_mw","pv_ac_mw")


class Feeder:
    """Run the original three-phase network and retain per-phase measurements."""

    def __init__(self, background_multiplier, data_root="data"):
        data = Path(data_root)
        self.master = (data / "original/power/ieee123/IEEE123Master.dss").resolve()
        self.scale_file = data.parent / "configs/scale.yaml"
        self.coupling_file = data.parent / "configs/coupling.yaml"
        scales = yaml.safe_load(self.scale_file.read_text(encoding="utf-8"))
        cfg = yaml.safe_load(self.coupling_file.read_text(encoding="utf-8"))["p123"]
        p123=scales["power_p123"]
        p33=scales["power_p33"]
        self.dc=tuple(p123["selected_dc_buses"])
        self.ev=tuple(p123["selected_cs_buses"])
        if self.dc!=tuple(cfg["selected_dc_buses"]) or self.ev!=tuple(cfg["selected_cs_buses"]):
            raise ValueError("P123 device bus mappings disagree across frozen contracts")
        self.ratio=float(p123["scale_factor_vs_p33"])
        self.vmin=p33["voltage_min_pu"]
        self.vmax=p33["voltage_max_pu"]
        self.charger_kw=float(p123["keep_physical_charger_kw"])
        self.background_multiplier=float(background_multiplier)
        if not np.isfinite(self.background_multiplier) or self.background_multiplier<=0:
            raise ValueError("background loading convention must be fixed before feeder initialization")
        self.engine=dss.NewContext()
        self.engine.Basic.AllowChangeDir(False)
        self._compile()

    def _compile(self):
        e=self.engine
        e.Text.Command(f"Compile [{self.master}]")
        e.Text.Command("Set MaxControlIter=50")
        p=q=0.
        for load in e.Loads.AllNames():
            e.Loads.Name(load)
            a,b=e.Loads.kW(),e.Loads.kvar()
            p+=a
            q+=b
            e.Loads.kW(a*self.background_multiplier)
            e.Loads.kvar(b*self.background_multiplier)
        if not np.allclose([p,q],[3490,1920],rtol=0,atol=1e-5):
            raise ValueError("original P123 parsed load basis changed")
        e.Solution.Solve()
        if not e.Solution.Converged():
            raise ValueError("P123 original base compile did not converge")
        labels=[("dc",self.dc),("ev",self.ev)]
        for kind,buses in labels:
            for j,bus in enumerate(buses):
                e.Circuit.SetActiveBus(bus)
                if not {1,2,3}.issubset(e.Bus.Nodes()):
                    raise ValueError(f"mapped P123 site is not three phase: {bus}")
                kv=e.Bus.kVBase()*np.sqrt(3)
                e.Text.Command(f"New Load.study_{kind}_{j} phases=3 conn=wye model=1 bus1={bus}.1.2.3 "
                               f"kV={kv:.12g} kW=0 kvar=0 vminpu=0.95 vmaxpu=1.05")
                if kind=="dc":
                    # The frozen renewable fields attach to DC1/2/3 in the
                    # P33 builder and follow those same devices to P123.
                    e.Text.Command(f"New Generator.study_renewable_{j} phases=3 conn=wye model=1 "
                                   f"bus1={bus}.1.2.3 kV={kv:.12g} kW=0 kvar=0 vminpu=0.95 vmaxpu=1.05")
        e.Solution.Solve()
        if not e.Solution.Converged():
            raise ValueError("P123 original model with mapped zero injections did not converge")

    def provenance(self):
        return {"master":record(self.master),"scale":record(self.scale_file),"coupling":record(self.coupling_file),
                "sources":[record(self.master.parent / name) for name in
                           ("IEEELinecodes.DSS", "IEEE123Loads.DSS", "IEEE123Regulators.DSS")],
                "dc_buses":self.dc,"ev_buses":self.ev,
                "renewable_colocations":dict(zip(RENEWABLE_FIELDS,self.dc,strict=True)),
                "ratio":self.ratio,"individual_charger_kW":self.charger_kw,
                "multiplier_on_raw_background_load_only":self.background_multiplier,
                "ampacity_definition":"native OpenDSS Lines.NormAmps; distinguish library defaults from explicit conductor data"}

    def _apply_and_solve(self, executed, normalization, ev_mw, forecast_weather):
        e=self.engine
        it=(.04+.16*np.asarray(executed)/normalization)*self.ratio
        ev_mw=np.asarray(ev_mw)
        if it.shape!=(3,) or ev_mw.shape!=(4,) or not np.all(np.isfinite(np.r_[it,ev_mw])):
            raise ValueError("missing original DC or charging injection")
        for j,p in enumerate(it):
            e.Loads.Name(f"study_dc_{j}")
            e.Loads.kW(1000*p*DC_FACTOR)
            e.Loads.kvar(1000*p*Q_DC)
            e.Generators.Name(f"study_renewable_{j}")
            e.Generators.kW(1000*self.ratio*float(forecast_weather[RENEWABLE_FIELDS[j]]))
            e.Generators.kvar(0.)
        for j,p in enumerate(ev_mw):
            e.Loads.Name(f"study_ev_{j}")
            e.Loads.kW(1000*p)
            e.Loads.kvar(1000*p*Q_EV)
        e.Solution.Solve()
        return it

    def active_power(self, executed, normalization, ev_mw, forecast_weather):
        self._apply_and_solve(executed,normalization,ev_mw,forecast_weather)
        if not self.engine.Solution.Converged():
            return None
        return -self.engine.Circuit.TotalPower()[0]/1000.

    def slot(self, executed, normalization, ev_mw, forecast_weather):
        it=self._apply_and_solve(executed,normalization,ev_mw,forecast_weather)
        e=self.engine
        if not e.Solution.Converged():
            return {"converged":False,"PCC_MW":None,"bus_phase":[],"line_phase":[]}
        voltage=[{"bus_phase":n,"voltage_pu":float(v)} for n,v in
                 zip(e.Circuit.AllNodeNames(),e.Circuit.AllBusMagPu(),strict=True)]
        current=[]
        for line in e.Lines.AllNames():
            e.Lines.Name(line)
            norm,emerg=e.Lines.NormAmps(),e.Lines.EmergAmps()
            e.Circuit.SetActiveElement(f"Line.{line}")
            nodes=e.CktElement.NodeOrder()
            amps=e.CktElement.CurrentsMagAng()[::2]
            ncond=e.CktElement.NumConductors()
            for j,(phase,amp) in enumerate(zip(nodes,amps,strict=True)):
                if phase in (1,2,3):
                    current.append({"line":line,"terminal":j//ncond+1,"phase":phase,"current_A":float(amp),
                                    "normal_A":float(norm) if norm>0 else None,"emergency_A":float(emerg) if emerg>0 else None})
        v_values=np.array([r["voltage_pu"] for r in voltage])
        limiting=max((r for r in current if r["normal_A"] is not None),
                     key=lambda r:r["current_A"]/r["normal_A"],default=None)
        count_unknown=sum(r["normal_A"] is None for r in current)
        overvoltage_or_low=bool(np.any((v_values<self.vmin)|(v_values>self.vmax)))
        native_ampacity_ok=(None if count_unknown or limiting is None else
                            limiting["current_A"]<=limiting["normal_A"])
        return {"converged":True,"PCC_MW":-e.Circuit.TotalPower()[0]/1000.,
                "PCC_Mvar":-e.Circuit.TotalPower()[1]/1000.,"voltage_min_pu":float(v_values.min()),
                "voltage_max_pu":float(v_values.max()),"voltage_gate_pass":not overvoltage_or_low,
                "line_native_limit_pass":native_ampacity_ok,"missing_native_limit_phases":count_unknown,
                "highest_current_to_native_limit":limiting,"control_iterations":e.Solution.ControlIterations(),
                "voltage_limits_pu":[self.vmin,self.vmax],"bus_phase":voltage,"line_phase":current,
                "heat_inlet_MWth":float(IT_HEAT*it.sum())}
