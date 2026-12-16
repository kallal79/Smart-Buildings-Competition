"""Causal adaptive HVAC control, version 1.0 (original implementation, MIT).

Physical formulation informed by the public Smart Buildings starter kit and
analytical controllers by Daniel Wu, jazivxt, Penguin, and royalacecat.
See SOURCES.md for links and distinctions. No external data or learned weights.
"""
from collections import deque
import math
import re
import numpy as np


class AdaptiveHVACPolicy:
    """Metadata-driven per-zone identification and feasible operating-point search."""
    AIR = 1207.2
    WATER = 125.4
    DISCHARGE = 308.15

    def __init__(self, building_meta_data, action_spec, margin=0.08,
                 water_target=345., gas_weight=.30, fit=True, recovery=1.,
                 reserve=.5, prestart=1., flow_search=False, arx=False):
        self.md = building_meta_data
        self.spec = action_spec
        self.margin = margin
        self.water_target = water_target
        self.gas_weight = gas_weight
        self.fit = fit
        self.recovery = recovery
        self.reserve = reserve
        self.prestart = prestart
        self.flow_search = flow_search
        self.arx = arx
        names = building_meta_data['observation_field_names']
        self.idx = {name:i for i,name in enumerate(names)}
        self.norm = building_meta_data['observation_normalization_metadata']
        self.anorm = building_meta_data.get('action_normalization_metadata', {})
        self.nc = building_meta_data['n_continuous_action']
        self.nd = building_meta_data['n_discrete_action']
        self.sat = list(building_meta_data['temp_indices'])
        self.pressure = list(building_meta_data['pressure_indices'])
        self.recirc = list(building_meta_data['recirculation_indices'])
        self.water = list(building_meta_data['water_indices'])
        key = lambda x: tuple(int(s) if s.isdigit() else s for s in re.split(r'(\d+)', str(x)))
        acts = building_meta_data['zone_action_indices']
        self.zones = sorted(acts, key=key)
        self.nz = len(self.zones)
        zi = {z:i for i,z in enumerate(self.zones)}
        self.temp_obs = np.array([self.idx[z+'_zone_air_temperature_sensor'] for z in self.zones])
        self.flow_obs = np.array([self.idx.get(z+'_supply_air_flowrate_setpoint', -1) for z in self.zones])
        self.damp = np.array([acts[z]['supply_air_damper_percentage_command'] for z in self.zones])
        self.valve = np.array([acts[z]['reheat_valve_percentage_command'] for z in self.zones])
        assignment = building_meta_data['ahu_zone_assignments']
        self.ahus = sorted(assignment, key=key)
        self.groups = [np.array([zi[r.replace('room_', 'VAV_')] for r in assignment[a]], int) for a in self.ahus]
        self.za = np.zeros(self.nz, int)
        for i,g in enumerate(self.groups):
            self.za[g] = i
        self.out_obs = [self.idx.get('ahs_'+a+'_outside_air_temperature_sensor') for a in self.ahus]
        self.w_obs = next((i for n,i in self.idx.items() if n.endswith('supply_water_temperature_sensor')), None)
        self.start = float(building_meta_data['morning_start_hour'])
        self.end = float(building_meta_data['evening_start_hour'])
        self.comfort = np.array(building_meta_data['comfort_temp_window'], float)
        self.eco = np.array(building_meta_data['eco_temp_window'], float)
        self.area, ua = self._geometry(building_meta_data.get('zone_map'))
        gain = .75*np.clip(300000/(3800*self.area+21000*np.sqrt(self.area)), .08, 2.5)
        self.prior_gain = gain
        self.theta = np.zeros((self.nz, 6))
        self.theta[:,0] = gain*self.area*.002
        self.theta[:,1] = gain*ua*.020
        self.theta[:,2:4] = [.18,.08]
        self.theta[:,4] = gain*self.area*.008
        self.theta[:,5] = gain
        self.P = np.broadcast_to(np.diag([.12,.20,.15,.15,.16,.8]), (self.nz,6,6)).copy()
        self.bias = np.zeros(self.nz)
        self.error = np.full(self.nz, .08)
        self.history = deque(maxlen=3)
        self.last_obs = None
        self.slow = None
        self.step = 0
        self.last_heat = -10000
        self.last_delta = np.zeros(self.nz)
        if self.arx:
            self.theta[:,2] = .7
            self.theta[:,3] = -.7*gain

    def _geometry(self, grid):
        # The map's connected rooms are numbered in row-major order.
        area = np.full(self.nz, 55.)
        ua = np.full(self.nz, 18.)
        if grid is None:
            return area, ua
        grid = np.asarray(grid)
        if grid.ndim != 2:
            return area, ua
        from scipy.ndimage import label
        lab, n = label(grid == 0)
        if n != self.nz:
            return area, ua
        counts = np.bincount(lab.ravel())[1:]
        edges = np.zeros(n+1)
        # Count exterior faces across either zero or one wall cell.
        for axis in [0,1]:
            for shift in [-1,1]:
                adjacent = np.roll(grid, shift, axis=axis)
                beyond = np.roll(grid, shift*2, axis=axis)
                exposed = ((adjacent==2) | ((adjacent==1)&(beyond==2))) & (lab>0)
                edges += np.bincount(lab[exposed], minlength=n+1)
        for j,z in enumerate(self.zones):
            number = int(re.search(r'(\d+)$', z).group())
            area[j] = max(1., .04*counts[number-1])
            ua[j] = max(.5, edges[number]*.6*1.3)
        return area, ua

    def _read(self, obs, index, kind, fallback):
        if index is None:
            return fallback
        v = float(obs[index])
        if 150 < v < 450:
            return v
        n = self.norm.get(kind, {})
        v = v*float(n.get('sample_std', 1.))+float(n.get('sample_mean', fallback))
        return v if np.isfinite(v) and 150<v<450 else fallback

    def _clock(self, obs):
        return math.atan2(obs[self.idx['hod_sin_000']],obs[self.idx['hod_cos_000']])%(2*math.pi)*12/math.pi

    def _features(self, t, outside, mode, slow):
        neighbor = np.zeros(self.nz)
        for g in self.groups:
            neighbor[g] = np.average(t[g], weights=self.area[g])
        return np.column_stack([np.ones(self.nz), np.clip((outside-t)/20,-5,5),
                                np.clip((slow-t)/5,-5,5), np.clip((neighbor-t)/5,-5,5),
                                np.full(self.nz,float(mode))])

    def _drift(self, t, outside, mode, observing=False):
        if self.arx:
            delta = self.last_delta if observing else t-self.current_measured
            h = (self.history[-2] if len(self.history)>1 else None) if observing else (self.history[-1] if self.history else None)
            power = np.zeros(self.nz) if h is None else h['G']*(h['sa']-t)+h['Q']
            f = self._storage_features(t,outside,mode,delta,power)
            return np.clip((np.sum(self.theta[:,:5]*f,axis=1)+self.bias)/(1+self.theta[:,1]/20),-5,5)
        return np.clip(np.sum(self.theta[:,:5]*self._features(t,outside,mode,self.slow),axis=1)+self.bias,-5,5)

    def _storage_features(self,t,outside,mode,delta,power):
        return np.column_stack([np.ones(self.nz),np.clip((outside-t)/20,-5,5),
                                np.clip(delta,-8,8),np.clip(power/1000,-100,100),
                                np.full(self.nz,float(mode))])

    def _response(self):
        return self.theta[:,5]/(1+self.theta[:,1]/20) if self.arx else self.theta[:,5]

    def _update_storage(self,t):
        if self.last_obs is None or len(self.history)<2:
            return
        h = self.history[-2]
        prev = self.history[-3] if len(self.history)>2 else None
        past_power = np.zeros(self.nz) if prev is None else prev['G']*(prev['sa']-self.last_obs)+prev['Q']
        f = self._storage_features(self.last_obs,h['oat'],h['mode'],self.last_delta,past_power)
        multiplier = 1+self.theta[:,1]/20
        g = self.theta[:,5]/1000
        pred = (multiplier*self.last_obs+np.sum(self.theta[:,:5]*f,axis=1)+self.bias+g*(h['G']*h['sa']+h['Q']))/(multiplier+g*h['G'])
        self.error = .94*self.error+.06*np.minimum(np.abs(t-pred),2)
        f = self._storage_features(t,h['oat'],h['mode'],self.last_delta,past_power)
        power = (h['G']*(h['sa']-t)+h['Q'])/1000
        x = np.column_stack([f,power]); dy = t-self.last_obs
        good = np.isfinite(x).all(axis=1)&(np.abs(dy)<=8)
        if self.fit and good.any():
            p = self.P[good]
            norm = np.max(np.sum(np.abs(p),axis=2),axis=1)
            p *= np.minimum(1.,10/np.maximum(norm,1e-9))[:,None,None]
            px = np.einsum('nij,nj->ni',p,x[good])
            k = px/(.997+np.sum(x[good]*px,axis=1))[:,None]
            innovation = np.clip(dy[good]-self.bias[good]-np.sum(x[good]*self.theta[good],axis=1),-2,2)
            proposed = self.theta[good]+k*innovation[:,None]
            lower = np.broadcast_to([-2.,0.,0.,-4.,0.,0.],proposed.shape).copy()
            upper = np.broadcast_to([2.,10.,.99,0.,2.,1.],proposed.shape).copy()
            lower[:,5] = .25*self.prior_gain[good]
            upper[:,5] = 4*self.prior_gain[good]
            proposed = np.clip(proposed,lower,upper)
            proposed[:,3] = np.maximum(proposed[:,3],-.99*proposed[:,5])
            self.theta[good] = proposed
            p = (p-np.einsum('ni,nj->nij',k,px))/.997
            self.P[good] = (p+p.transpose(0,2,1))/2
        self.bias = np.clip(.65*self.bias+.35*np.clip(dy-np.sum(self.theta*x,axis=1),-5,5),-5,5)
        self.last_delta = dy

    def _update(self, t):
        if self.arx:
            return self._update_storage(t)
        if self.last_obs is None or len(self.history)<2:
            return
        h = self.history[-2]  # public zone sensor is one action behind
        f = self._features(self.last_obs,h['oat'],h['mode'],h['slow'])
        g = self.theta[:,5]/1000
        pred = (self.last_obs+np.sum(self.theta[:,:5]*f,axis=1)+self.bias+g*(h['G']*h['sa']+h['Q']))/(1+g*h['G'])
        self.error = .94*self.error+.06*np.minimum(np.abs(t-pred),2.)
        power = (h['G']*(h['sa']-t)+h['Q'])/1000
        x = np.column_stack([f,power])
        dy = t-self.last_obs
        good = np.isfinite(x).all(axis=1) & np.isfinite(dy) & (np.abs(dy)<=3)
        if self.fit and good.any():
            p = self.P[good]
            # Bounded covariance avoids quiet-period numerical inflation.
            norm = np.max(np.sum(np.abs(p),axis=2),axis=1)
            p *= np.minimum(1.,20/np.maximum(norm,1e-9))[:,None,None]
            px = np.einsum('nij,nj->ni',p,x[good])
            k = px/(.997+np.sum(x[good]*px,axis=1))[:,None]
            innovation = np.clip(dy[good]-self.bias[good]-np.sum(x[good]*self.theta[good],axis=1),-2,2)
            proposed = self.theta[good]+k*innovation[:,None]
            low = np.zeros_like(proposed)
            high = np.broadcast_to([2.,5.,2.,2.,2.,1.],proposed.shape).copy()
            low[:,0] = -2
            low[:,5] = .5*self.prior_gain[good]
            high[:,5] = 1.5*self.prior_gain[good]
            self.theta[good] = np.clip(proposed,low,high)
            p = (p-np.einsum('ni,nj->nij',k,px))/.997
            self.P[good] = (p+p.transpose(0,2,1))/2
        residual = np.clip(dy-np.sum(self.theta*x,axis=1),-5,5)
        self.bias = np.clip(.65*self.bias+.35*residual,-5,5)

    def _targets(self, obs, t):
        now = bool(obs[self.idx['comfort_mode_now']]>.5)
        soon = bool(obs[self.idx['comfort_mode_soon']]>.5)
        hour = self._clock(obs)
        occupied = float(obs[self.idx['num_occupants']]) if 'num_occupants' in self.idx else 1.
        if now and not (occupied==0 and .5-1e-6 <= (hour-self.start)%24 < (self.end-self.start)%24):
            padding = self.margin+np.clip(self.reserve*(self.error-.08),0,.25)
            padding = np.where(self.error<.01,padding-self.margin*.5,padding)
            lo = self.comfort[0]+padding
            hi = self.comfort[1]-padding
        elif soon and not now:
            remaining = (self.start-hour)%24
            progress = np.clip(1-remaining/self.prestart,0,1)
            lo = np.full(self.nz,self.eco[0]+progress*(self.comfort[0]-self.eco[0])+self.margin)
            hi = np.full(self.nz,self.eco[1]+progress*(self.comfort[1]-self.eco[1])-self.margin)
        else:
            lo = np.full(self.nz,274.)
            hi = np.full(self.nz,307.)
        lo = np.minimum(lo,t+np.maximum(lo-t,0)/self.recovery)
        hi = np.maximum(hi,t-np.maximum(t-hi,0)/self.recovery)
        return lo,hi,now

    def _encode(self, kind, value, bounds):
        spec = self.anorm.get(kind)
        if spec is None:
            spec = next((v for k,v in self.anorm.items() if k.endswith(kind)),{})
        a = spec.get('min_native_value',bounds[0]); b = spec.get('max_native_value',bounds[1])
        return np.clip(2*(np.asarray(value)-a)/(b-a)-1,-1,1)

    def _search(self, ids, t, drift, lo, hi, flow, oat, tw):
        t,d,l,h,g,f = t[ids],drift[ids],lo[ids],hi[ids],self._response()[ids],flow[ids]
        tin = np.average(t,weights=self.area[ids])
        sat = np.arange(285.,305.01,.5)
        sat = np.r_[sat,np.clip(np.min(h)-1.5,285,305)]
        setpoint = np.repeat(sat,2)
        rec = np.full(setpoint.shape,.7)
        if oat<tin-.5:
            rec[1::2] = np.clip((sat-oat)/(tin-oat),0,.7)
        mixed = rec*tin+(1-rec)*oat
        sa = np.minimum(mixed,setpoint)[:,None]
        cool = np.maximum(t+d-h,0)*1000/g
        heat = np.maximum(l-t-d,0)*1000/g
        fc = cool[None,:]/(self.AIR*np.maximum(h[None,:]-sa,.05))
        fh = heat[None,:]/(self.AIR*np.maximum(self.DISCHARGE-l[None,:],.5))
        water_cap = self.WATER*np.sqrt(20)*np.maximum(tw-sa,0)
        fh = np.minimum(fh,water_cap/(self.AIR*np.maximum(self.DISCHARGE-sa,.1)))
        need = np.maximum(fc,fh)
        pressure = np.clip(2000*np.max(need/f[None,:],axis=1)**2,200,2000)
        damper = np.clip(need/(f[None,:]*np.sqrt(pressure[:,None]/2000)),.1,1)
        F = damper*f[None,:]*np.sqrt(pressure[:,None]/2000)
        G = self.AIR*F
        Q = np.minimum(np.maximum((l-t-d)[None,:]*1000/g[None,:]+G*(l[None,:]-sa),0),
                       np.minimum(G*np.maximum(self.DISCHARGE-sa,0),water_cap))
        pred = (t+d+g[None,:]*(G*sa+Q)/1000)/(1+g[None,:]*G/1000)
        err = np.maximum(l-pred,0)+np.maximum(pred-h,0)
        energy = F.sum(axis=1)*(pressure*(2-rec)/.9+self.AIR*np.maximum(mixed-sa[:,0],0)/3.5)
        loss = energy+self.gas_weight*Q.sum(axis=1)+65000*np.sum(err+2*err**2,axis=1)
        offerr = np.maximum(l-t-d,0)+np.maximum(t+d-h,0)
        best = np.argmin(loss)
        if 65000*np.sum(offerr+2*offerr**2)<=loss[best]:
            return 0,305.,0.,.7,np.full(len(ids),.1),np.zeros(len(ids)),np.full(len(ids),mixed[best]),np.zeros(len(ids))
        return 1,setpoint[best],pressure[best],rec[best],damper[best],G[best],np.full(len(ids),sa[best,0]),Q[best]

    def get_action(self, obs):
        obs = np.asarray(obs,float)
        norm = self.norm['zone_air_temperature_sensor']
        raw = obs[self.temp_obs]
        measured = np.where(raw>150,raw,raw*norm['sample_std']+norm['sample_mean'])
        measured = np.where(np.isfinite(measured),measured,294. if self.last_obs is None else self.last_obs)
        self.current_measured = measured
        if self.slow is None:
            self.slow = measured.copy()
        self._update(measured)
        outside = np.array([self._read(obs,i,'outside_air_temperature_sensor',290.) for i in self.out_obs])
        t = measured.copy()
        if self.history:
            h = self.history[-1]
            drift = self._drift(t,h['oat'],h['mode'],observing=True)
            gain = self._response()/1000
            t = (t+drift+gain*(h['G']*h['sa']+h['Q']))/(1+gain*h['G'])
            t = np.clip(t,measured-8,measured+8)
        lo,hi,mode = self._targets(obs,t)
        drift = self._drift(t,outside[self.za],mode)
        flow = np.full(self.nz,2.)
        valid = self.flow_obs>=0
        flow[valid] = obs[self.flow_obs[valid]]
        flow = np.where(np.isfinite(flow)&(flow>0),np.clip(flow,.01,100),2.)
        tw = self._read(obs,self.w_obs,'supply_water_temperature_sensor',340.)
        c = np.full(self.nc,-1.,np.float32); b = np.zeros(self.nd,np.int32)
        G = np.zeros(self.nz); Q = np.zeros(self.nz); sa = outside[self.za].copy()
        for i,ids in enumerate(self.groups):
            run,sat,p,rec,damper,gg,ss,qq = self._search(ids,t,drift,lo,hi,flow,outside[i],tw)
            b[i] = run
            c[self.sat[i]] = self._encode(self.ahus[i]+'_supply_air_temperature_setpoint',sat,(285,305))
            c[self.pressure[i]] = self._encode(self.ahus[i]+'_supply_air_static_pressure_setpoint',p,(0,2000))
            c[self.recirc[i]] = self._encode(self.ahus[i]+'_recirculation_percentage_command',rec,(0,1))
            c[self.damp[ids]] = self._encode('supply_air_damper_percentage_command',damper,(0,1))
            G[ids],sa[ids],Q[ids] = gg,ss,qq
        if np.any(Q>10) or np.any(t+drift<lo):
            self.last_heat = self.step
        target = self.water_target if self.step-self.last_heat<864 else 310.
        needs = Q/(self.WATER*np.maximum(tw-sa,1))
        dp = float(np.clip(np.max(needs)**2*1.001,0,20))
        valves = np.clip(needs/np.sqrt(dp),0,1) if dp>1e-8 else np.zeros(self.nz)
        b[-1] = dp>1e-8
        c[self.valve] = self._encode('reheat_valve_percentage_command',valves,(0,1))
        if self.water:
            c[self.water[0]] = self._encode('supply_water_temperature_setpoint',target,(310,350))
        if len(self.pressure)>len(self.groups):
            c[self.pressure[-1]] = self._encode('differential_pressure_setpoint',dp,(0,20))
        Q = np.minimum(self.WATER*np.sqrt(dp)*valves*np.maximum(tw-sa,0),G*np.maximum(self.DISCHARGE-sa,0))
        self.history.append(dict(G=G,sa=sa,Q=Q,oat=outside[self.za],mode=mode,slow=self.slow.copy()))
        self.slow += (t-self.slow)/48
        self.last_obs = measured.copy()
        self.step += 1
        return {'continuous_action':np.clip(np.nan_to_num(c,nan=-1.),-1,1).astype(np.float32),
                'discrete_action':b}

"""Observation-only schedule supervision of the causal controller (MIT).

Independent implementation inspired by Morev's CtrlX paper/controller:
https://github.com/MorS1337/sb26-stop-heating
No source from that repository is embedded here; no tank-accounting strategy.
"""
import numpy as np
BasePolicy = AdaptiveHVACPolicy


class AdaptiveHVACPolicy(BasePolicy):
    def __init__(self, building_meta_data, action_spec, cold_clip=8.,
                 arrival_lead=.25, size_power=.5, **kwargs):
        super().__init__(building_meta_data, action_spec, **kwargs)
        self.cold_clip = cold_clip
        self.arrival_lead = arrival_lead
        self.size_scale = np.clip((np.median(self.area)/self.area)**size_power,.5,2.)

    def _drift(self, t, outside, mode, observing=False):
        if self.arx:
            return super()._drift(t,outside,mode,observing)
        raw = np.sum(self.theta[:,:5]*self._features(t,outside,mode,self.slow),axis=1)+self.bias
        return np.clip(raw,-self.cold_clip,5.)

    def _targets(self, obs, t):
        lo,hi,now = super()._targets(obs,t)
        soon = bool(obs[self.idx['comfort_mode_soon']]>.5)
        hour = self._clock(obs)
        if soon and not now:
            remaining=(self.start-hour)%24
            # A short, size-weighted final recovery lead, gated by official schedule.
            full=self.comfort[0]+self.margin*self.size_scale
            target=np.minimum(full,t+np.maximum(full-t,0)/self.recovery)
            lo=np.where(remaining<=self.arrival_lead*self.size_scale,np.maximum(lo,target),lo)
        elif now and np.any(lo>280):
            shift=self.margin*(self.size_scale-1)
            lo=lo+shift
            hi=hi-shift
        return lo,hi,now

"""Causal state-gated early recovery ablation; no forecasts or scenario identities."""
import math
import numpy as np
Supervisor = AdaptiveHVACPolicy


class AdaptiveHVACPolicy(Supervisor):
    def __init__(self,building_meta_data,action_spec,**kwargs):
        super().__init__(building_meta_data,action_spec,**kwargs)
        self.early_mask=None

    def _targets(self,obs,t):
        lo,hi,now=super()._targets(obs,t)
        hour=self._clock(obs)
        remaining=(self.start-hour)%24
        if now or remaining>2.:
            self.early_mask=None
            return lo,hi,now
        # The cyclic weekday sensor is public metadata-defined observation.
        if 'dow_sin_000' not in self.idx or 'dow_cos_000' not in self.idx:
            return lo,hi,now
        angle=math.atan2(obs[self.idx['dow_sin_000']],obs[self.idx['dow_cos_000']])%(2*math.pi)
        weekday=int(round(angle*7/(2*math.pi)))%7
        if weekday>=5:
            return lo,hi,now
        if self.early_mask is None:
            self.early_mask=np.zeros(self.nz,bool)
            for ids in self.groups:
                self.early_mask[ids]=float(np.mean(self.comfort[0]-t[ids]))>6.
        # Only cold groups start early; warm groups keep the existing last-hour ramp.
        progress=np.clip(1-remaining/2.,0,1)
        target=self.eco[0]+progress*(self.comfort[0]-self.eco[0])+self.margin
        target=np.minimum(target,t+np.maximum(target-t,0)/self.recovery)
        lo=np.where(self.early_mask,np.maximum(lo,target),lo)
        return lo,hi,now

BaselinePolicy = AdaptiveHVACPolicy

"""Flow-consistent operating-point search for the corrected public simulator.

Original MIT implementation. Public physics reference: starter-kit PR #3,
https://github.com/smart-buildings-2026/starter-kit/pull/3 .
No simulator imports, forecasts, scenario identifiers or external data.
"""
import numpy as np
Base = AdaptiveHVACPolicy


class AdaptiveHVACPolicy(Base):
    def _search(self, ids, t, drift, lo, hi, flow, oat, tw):
        t,d,l,h,g,f = t[ids],drift[ids],lo[ids],hi[ids],self._response()[ids],flow[ids]
        sat = np.r_[np.arange(285.,305.01,.5),np.clip(np.min(h)-1.5,285,305)]
        setpoint=np.repeat(sat,2)
        tin=np.full(len(setpoint),np.average(t,weights=self.area[ids]))
        cool=np.maximum(t+d-h,0)*1000/g
        heat=np.maximum(l-t-d,0)*1000/g
        # Fixed-point iterations couple return mixing with the chosen dampers.
        for iteration in range(6):
            rec=np.full(len(setpoint),.7)
            rec[1::2]=np.where(oat<tin[1::2]-.5,
                np.clip((sat-oat)/np.maximum(tin[1::2]-oat,.5),0,.7),.7)
            mixed=rec*tin+(1-rec)*oat
            sa=np.minimum(mixed,setpoint)[:,None]
            fc=cool[None,:]/(self.AIR*np.maximum(h[None,:]-sa,.05))
            fh=heat[None,:]/(self.AIR*np.maximum(self.DISCHARGE-l[None,:],.5))
            water_cap=self.WATER*np.sqrt(20)*np.maximum(tw-sa,0)
            fh=np.minimum(fh,water_cap/(self.AIR*np.maximum(self.DISCHARGE-sa,.1)))
            need=np.maximum(fc,fh)
            pressure=np.clip(2000*np.max(need/f[None,:],axis=1)**2,200,2000)
            damper=np.clip(need/(f[None,:]*np.sqrt(pressure[:,None]/2000)),.1,1)
            F=damper*f[None,:]*np.sqrt(pressure[:,None]/2000)
            tin=np.sum(F*t,axis=1)/F.sum(axis=1)
        # The actual mixture is determined by these dampers, not floor areas.
        mixed=rec*tin+(1-rec)*oat
        sa=np.minimum(mixed,setpoint)[:,None]
        G=self.AIR*F
        water_cap=self.WATER*np.sqrt(20)*np.maximum(tw-sa,0)
        Q=np.minimum(np.maximum((l-t-d)[None,:]*1000/g[None,:]+G*(l[None,:]-sa),0),
                     np.minimum(G*np.maximum(self.DISCHARGE-sa,0),water_cap))
        pred=(t+d+g[None,:]*(G*sa+Q)/1000)/(1+g[None,:]*G/1000)
        err=np.maximum(l-pred,0)+np.maximum(pred-h,0)
        energy=F.sum(axis=1)*(pressure*(2-rec)/.9+self.AIR*np.maximum(mixed-sa[:,0],0)/3.5)
        loss=energy+self.gas_weight*Q.sum(axis=1)+65000*np.sum(err+2*err**2,axis=1)
        offerr=np.maximum(l-t-d,0)+np.maximum(t+d-h,0)
        best=np.argmin(loss)
        if 65000*np.sum(offerr+2*offerr**2)<=loss[best]:
            return 0,305.,0.,.7,np.full(len(ids),.1),np.zeros(len(ids)),np.full(len(ids),mixed[best]),np.zeros(len(ids))
        return 1,setpoint[best],pressure[best],rec[best],damper[best],G[best],np.full(len(ids),sa[best,0]),Q[best]

CandidatePolicy = AdaptiveHVACPolicy

# BUILD OUTPUT
if __name__ == "__main__":
    from pathlib import Path
    out=Path("/kaggle/working")
    source=Path(__file__).read_text().split("\n# BUILD OUTPUT")[0]
    (out/"hvac_policy.py").write_text(source)
    (out/'README.md').write_text('# Flow-consistent causal HVAC policy\nOriginal code, MIT licensed. Matching code version: 1d79e20ebbb7325d7cb1316247226e339f946537f1ca9c74343439e76fa35bda.\nFiles are self-owned code and documentation only; no competition data, labels,\nweather, logs or third-party source is redistributed.\nSources: https://github.com/smart-buildings-2026/starter-kit (PR #3 physics),\nhttps://github.com/MorS1337/sb26-stop-heating (schedule and reset inspiration),\nhttps://arxiv.org/abs/2410.03756 (cross-building benchmark),\nhttps://www.kaggle.com/code/penguin069/smart-buildings-deep-fine-search-lean-margin\n(operating-point search and causal reserve), Daniel Wu and jazivxt (attributed\nthrough that notebook). Independent compact implementation, not novel physics.\nRun this script on Kaggle CPU without inputs; it emits importable hvac_policy.py.\nUse the companion notebook arsen123/smart-buildings-causal-adaptive-hvac,\nattach competition neurips-2026-smart-buildings, disable Internet, and Run All.\nValidation uses original competition inputs with public starter-kit commit\n1fb75606d12e016463fbc63de704967c5b2bf9d5, not the older input archive simulator.\nNo custom simulator is imported by inference; only the official server is used.\n')
    (out/'LICENSE').write_text('MIT License\n\nCopyright (c) 2026 Smart Buildings Causal HVAC notebook contributors\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\nof this software and associated documentation files (the "Software"), to deal\nin the Software without restriction, including without limitation the rights\nto use, copy, modify, merge, publish, distribute, sublicense, and/or sell\ncopies of the Software, and to permit persons to whom the Software is\nfurnished to do so, subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all\ncopies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\nIMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\nFITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\nAUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\nLIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\nOUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN\nTHE SOFTWARE.\n')
    (out/'run_one.py').write_text("import sys, json, time, importlib, argparse, os, hashlib\nfrom pathlib import Path\nORIGINAL_CWD=Path.cwd()\nROOT=Path(os.environ.get('SMART_BUILDINGS_DATA','./competition_data')).resolve(); sys.path.insert(0,str(ROOT)); os.chdir(ROOT)\nCODE_ROOT=Path(os.environ.get('SMART_BUILDINGS_CODE',str(ROOT))).resolve()\nsys.path.insert(0,str(CODE_ROOT))\nimport numpy as np\nfrom smart_buildings import evaluate as ev\nfrom smart_buildings.smart_control.utils.scenario_generator import SimulationTracker\np=argparse.ArgumentParser(); p.add_argument('--policy'); p.add_argument('--cls',default='CandidatePolicy')\np.add_argument('--scen'); p.add_argument('--params',default='{}'); p.add_argument('--steps',type=int,default=8640); p.add_argument('--out')\na=p.parse_args()\na.policy=str((ORIGINAL_CWD/a.policy).resolve())\nif a.out: a.out=str((ORIGINAL_CWD/a.out).resolve())\nsys.path.insert(0,str(Path(a.policy).parent))\nmod=importlib.import_module(Path(a.policy).stem)\nd=ROOT/'smart_buildings/training_scenarios'/a.scen\nenv=ev.load_hybrid_environment(d/'config.gin')\ntr=SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False)\nenv.metrics_path=None; env._occupancy_normalization_constant=125.0\nmd=ev.create_building_meta_data(env,d); spec=env.action_spec()\npol=getattr(mod,a.cls)(md,spec,**json.loads(a.params))\ntr.reset(); obs=tr.last_obs; t0=time.time(); ah=hashlib.sha256()\nfor i in range(a.steps):\n    act=ev.validate_action(pol.get_action(obs),spec)\n    for k in sorted(act): ah.update(np.asarray(act[k]).tobytes())\n    obs,_,te,tu,_=tr.step(act)\n    if (i+1)%1440==0: print('progress', a.scen, i+1, time.time()-t0, flush=True)\n    if te or tu: break\nr=np.array(tr.rewards,float)\nrc=tr.reward_components\nres=dict(scen=a.scen,params=a.params,policy=a.policy,steps=len(r),loss=float(-r.mean()),sec=time.time()-t0)\nres['action_sha256']=ah.hexdigest(); res['policy_sha256']=hashlib.sha256(Path(a.policy).read_bytes()).hexdigest()\nres['simulator_code_root']=str(CODE_ROOT)\ntry:\n    import pandas as pd; df=pd.DataFrame(rc); res['comp']={k:float(df[k].mean()) for k in df.columns if df[k].dtype.kind=='f'}\nexcept Exception as e: pass\nprint(json.dumps(res),flush=True)\nif a.out: open(a.out,'a').write(json.dumps(res)+'\\n')\n")
    (out/'requirements.txt').write_text('absl-py==2.5.1\ncloudpickle==3.1.3\ncontourpy==1.4.0\ncycler==0.12.1\nfarama-notifications==0.0.6\nfonttools==4.68.0\ngin-config==0.5.0\ngymnasium==1.4.0\nholidays==0.109\njoblib==1.6.0\nkiwisolver==1.5.1\nllvmlite==0.50.0\nmatplotlib==3.11.2\nnarwhals==2.29.0\nnumba==0.68.1\nnumpy==2.5.5\nopencv-python-headless==5.1.0.95\npackaging==26.3\npandas==3.1.1\npillow==13.0.0\nplotly==7.1.0\nprotobuf==7.36.2\npyparsing==3.3.3\npython-dateutil==2.9.0.post0\npytz==2026.6\npyyaml==6.0.4\nscikit-learn==1.9.1\nscipy==1.18.1\nseaborn==0.13.2\nsix==1.17.0\nthreadpoolctl==3.8.0\ntyping-extensions==4.16.0\ntzdata==2026.6\n')
    print("Importable policy, runner, requirements and provenance written; no input files copied.")
