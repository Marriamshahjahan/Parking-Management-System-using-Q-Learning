"""
Q-Learning Parking Lot — Fixed & Enhanced Dashboard

Fixes:
  - X only shown on collision cars during shake, never on normal cars
  - Collision cars tracked in sim.col_cars, cleaned up properly
  - Full lot: incoming car drives along road and passes by (no entry)
  - Slot freed: car removed cleanly, slot turns green, no ghost
  - Convergence: Q stable across 4 consecutive episodes -> converged
  - remove_car only acts if slot is truly occupied with a PARKED car
"""

import pygame, numpy as np, random, math, sys, time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from enum import Enum, auto

# ══════════════════════════════════════════════════════════════
#  SCREEN & GRID
# ══════════════════════════════════════════════════════════════
W, H    = 1580, 850
HALF_W  = W // 2
HALF_H  = H // 2
FPS     = 60

ROWS, COLS = 2, 2
NUM_SLOTS  = ROWS * COLS

ROAD_X   = 40
ROAD_W   = 70
ENTRY_Y  = 80
EXIT_Y   = HALF_H - 80

LOT_X    = ROAD_X + ROAD_W + 30
LOT_Y    = 80
SLOT_W   = 140
SLOT_H   = 110
SLOT_GAP = 30

ALPHA         = 0.15
GAMMA         = 0.90
EPS_START     = 1.0
EPS_MIN       = 0.05
EPS_DECAY     = 0.993
COLLISION_REW = -50

AUTO_ACTION_INTERVAL = 0.55
AUTO_REMOVE_AFTER    = 2.8

# ══════════════════════════════════════════════════════════════
#  PALETTE
# ══════════════════════════════════════════════════════════════
C_BG        = (11,  14,  22)
C_PANEL     = (16,  20,  32)
C_CARD      = (22,  28,  44)
C_DIVIDER   = (38,  46,  68)
C_ROAD      = (30,  34,  46)
C_CURB      = (50,  56,  74)
C_DASH      = (140, 140, 140)
C_FREE      = (29,  185,  84)
C_OCC       = (220,  55,  55)
C_HIGHLIGHT = (255, 200,  30)
C_SLOT_BDR  = (50,  60,  85)
C_TEXT      = (230, 235, 245)
C_DIM       = (110, 120, 145)
C_WHITE     = (255, 255, 255)
C_BLUE      = ( 82, 175, 255)
C_GREEN     = ( 50, 215, 110)
C_RED       = (230,  65,  65)
C_YELLOW    = (255, 205,  50)
C_ORANGE    = (255, 150,  55)
C_CYAN      = ( 50, 220, 200)
C_PURPLE    = (180, 110, 255)
HM_NEG      = (180,  30,  30)
HM_ZERO     = ( 22,  28,  50)
HM_POS      = (255, 205,  40)

CAR_PALETTE = [
    ( 82,175,255),(255,110, 80),(100,230,140),
    (230,145,255),(255,205, 50),( 60,215,205),
]

def lc(a, b, t):
    t = max(0., min(1., t))
    return tuple(int(a[i]+(b[i]-a[i])*t) for i in range(3))

def heatmap_color(v, vmin, vmax):
    if vmax == vmin: return HM_ZERO
    if v >= 0:
        return lc(HM_ZERO, HM_POS, min(v/max(vmax,0.01),1.))
    return lc(HM_ZERO, HM_NEG, min(abs(v)/max(abs(vmin),0.01),1.))

# ══════════════════════════════════════════════════════════════
#  ENUMS & DATA CLASSES
# ══════════════════════════════════════════════════════════════
class CarState(Enum):
    ENTERING  = auto()   # driving into lot
    PARKED    = auto()   # sitting in slot
    UNPARKING = auto()   # reversing out of slot
    EXITING   = auto()   # driving off screen bottom
    PASSING   = auto()   # lot full -> drives past on road
    COL_GOING = auto()   # collision car driving toward occupied slot
    COL_SHAKE = auto()   # collision car shaking at slot
    COL_LEAVE = auto()   # collision car reversing out

@dataclass
class Slot:
    idx: int; row: int; col: int
    rect: pygame.Rect
    occupied:        bool  = False
    car_id:          Optional[int] = None
    hi_timer:        float = 0.0
    park_start:      float = 0.0
    last_q:          float = 0.0
    collision_flash: float = 0.0

    @property
    def center(self): return self.rect.center
    @property
    def lane_y(self): return self.rect.top - SLOT_GAP - 8

_car_ctr = 0

@dataclass
class Car:
    id: int; color: tuple; target_slot: int
    state: CarState = CarState.ENTERING
    x: float = 0.; y: float = 0.; angle: float = 0.
    speed: float = 2.0
    wps:  List[Tuple[float,float]] = field(default_factory=list)
    wi:   int   = 0
    shake_timer: float = 0.0
    shake_ox:    float = 0.0
    shake_oy:    float = 0.0
    W = 26; H = 44

def _next_id():
    global _car_ctr; _car_ctr += 1; return _car_ctr

def make_car(target_slot, color_idx, state=CarState.ENTERING):
    return Car(
        id=_next_id(),
        color=CAR_PALETTE[color_idx % len(CAR_PALETTE)],
        target_slot=target_slot,
        state=state,
        x=float(ROAD_X + ROAD_W//2),
        y=float(ENTRY_Y - 80),
        angle=180.)

@dataclass
class StepRecord:
    episode:    int
    prev_state: List[int]
    action:     int
    reward:     float
    next_state: List[int]
    q_old:      float
    best_next:  float
    td_target:  float
    td_error:   float
    q_new:      float
    epsilon:    float
    policy:     str
    collision:  bool = False

    @property
    def ep(self): return self.episode

# ══════════════════════════════════════════════════════════════
#  PARTICLES
# ══════════════════════════════════════════════════════════════
@dataclass
class Particle:
    x:float; y:float; vx:float; vy:float
    life:float; max_life:float; color:tuple; size:float

_particles: List[Particle] = []

def spawn_particles(x, y, count=24):
    for _ in range(count):
        ang = random.uniform(0, math.tau)
        spd = random.uniform(1.5, 5.0)
        col = random.choice([C_RED, C_ORANGE, C_YELLOW, C_WHITE])
        lf  = random.uniform(0.4, 1.0)
        _particles.append(Particle(
            x,y, math.cos(ang)*spd, math.sin(ang)*spd,
            lf, lf, col, random.uniform(2,5)))

def update_particles(dt):
    dead=[]
    for p in _particles:
        p.x+=p.vx*60*dt; p.y+=p.vy*60*dt
        p.vy+=0.08; p.life-=dt
        if p.life<=0: dead.append(p)
    for p in dead: _particles.remove(p)

def draw_particles(surf):
    for p in _particles:
        a   = p.life/p.max_life
        col = lc(C_BG, p.color, a)
        sz  = max(1, int(p.size*a))
        pygame.draw.circle(surf, col, (int(p.x),int(p.y)), sz)

# ══════════════════════════════════════════════════════════════
#  AGENT
# ══════════════════════════════════════════════════════════════
class Agent:
    def __init__(self):
        self.Q   = np.zeros((2**NUM_SLOTS, NUM_SLOTS), dtype=np.float32)
        self.epsilon  = EPS_START
        self.episode  = 0
        self.last:    Optional[StepRecord] = None
        self.history: deque = deque(maxlen=6)
        # Convergence: Q snapshots over last 4 episodes
        self._q_snaps: deque = deque(maxlen=4)
        self.converged = False
        self.converged_at_episode: Optional[int] = None

    def state_idx(self, occ):
        v=0
        for b in occ: v=(v<<1)|int(b)
        return v

    def choose(self, occ):
        s=self.state_idx(occ)
        if random.random()<self.epsilon:
            return random.randint(0,NUM_SLOTS-1),"explore"
        return int(np.argmax(self.Q[s])),"exploit"

    def update(self, occ_s, action, reward, occ_s2, policy,
               collision=False) -> StepRecord:
        s  = self.state_idx(occ_s)
        s2 = self.state_idx(occ_s2)
        q_old     = float(self.Q[s, action])
        best_next = float(np.max(self.Q[s2]))
        td_target = reward + GAMMA*best_next
        td_error  = td_target - q_old
        q_new     = q_old + ALPHA*td_error
        self.Q[s, action] = q_new

        self.epsilon = max(EPS_MIN, self.epsilon*EPS_DECAY)
        self.episode += 1

        # Convergence tracking (silent — no popup)
        if not self.converged:
            snap = self.Q.flatten().copy()
            self._q_snaps.append(snap)
            if len(self._q_snaps)==4 and self.episode>20:
                diffs=[np.max(np.abs(self._q_snaps[i+1]-self._q_snaps[i]))
                       for i in range(3)]
                if all(d<0.08 for d in diffs):
                    self.converged=True
                    self.converged_at_episode=self.episode

        rec=StepRecord(
            episode=self.episode,
            prev_state=list(map(int,occ_s)), action=action, reward=reward,
            next_state=list(map(int,occ_s2)),
            q_old=q_old, best_next=best_next,
            td_target=td_target, td_error=td_error, q_new=q_new,
            epsilon=self.epsilon, policy=policy, collision=collision)
        self.last=rec
        self.history.appendleft(rec)
        return rec

# ══════════════════════════════════════════════════════════════
#  SIMULATION
# ══════════════════════════════════════════════════════════════
class Sim:
    def __init__(self, agent:Agent):
        self.agent    = agent
        self.slots:   List[Slot] = []
        self.cars:    List[Car]  = []     # normal parked/moving cars
        self.col_cars:List[Car]  = []     # collision-only cars
        self.msg=""; self.msg_t=0.
        self._cidx=0
        self._build_slots()

    def _build_slots(self):
        for r in range(ROWS):
            for c in range(COLS):
                idx=r*COLS+c
                self.slots.append(Slot(
                    idx=idx,row=r,col=c,
                    rect=pygame.Rect(
                        LOT_X+c*(SLOT_W+SLOT_GAP),
                        LOT_Y+r*(SLOT_H+SLOT_GAP+20),
                        SLOT_W,SLOT_H)))

    def occ(self): return [s.occupied for s in self.slots]

    def add_car(self):
        occ=self.occ()

        # ── All slots full: car passes by on road ─────────────
        if all(occ):
            self.agent.update(occ,0,-2,occ[:],"exploit")
            self.msg="Lot FULL — car passes by  →  −2"
            self.msg_t=3.
            pcar=make_car(-1,self._cidx,state=CarState.PASSING)
            self._cidx+=1
            rx=ROAD_X+ROAD_W//2
            pcar.wps=[(rx,ENTRY_Y),(rx,EXIT_Y+140)]
            pcar.wi=0
            self.cars.append(pcar)
            return

        action,policy=self.agent.choose(occ)
        sl=self.slots[action]

        # ── Collision: agent chose occupied slot ───────────────
        if sl.occupied:
            self.agent.update(occ,action,COLLISION_REW,occ[:],
                              policy,collision=True)
            sl.collision_flash=0.9
            spawn_particles(sl.center[0],sl.center[1])

            ccar=make_car(action,self._cidx+5,state=CarState.COL_GOING)
            self._cidx+=1
            rx=ROAD_X+ROAD_W//2; sx,sy=sl.center
            ccar.wps=[(rx,ENTRY_Y),(rx,sl.lane_y),(sx,sl.lane_y),(sx,float(sy))]
            ccar.wi=0; ccar.speed=2.5
            self.col_cars.append(ccar)

            self.msg=(f"💥 COLLISION! Slot {action} occupied"
                      f"  →  {COLLISION_REW}  [{policy.upper()}]")
            self.msg_t=3.
            return

        # ── Good pick ──────────────────────────────────────────
        occ_b=occ[:]
        sl.occupied=True; sl.hi_timer=1.8; sl.park_start=time.time()
        occ_a=self.occ()
        rec=self.agent.update(occ_b,action,+10,occ_a,policy)
        sl.last_q=rec.q_new

        car=make_car(action,self._cidx)
        self._cidx+=1
        sl.car_id=car.id
        _plan_entry(car,sl)
        self.cars.append(car)
        self.msg=f"Slot {action} → +10  [{policy.upper()}]"
        self.msg_t=3.

    def remove_car(self, sl:Slot):
        """Remove car from slot only if it's truly parked there."""
        if not sl.occupied or sl.car_id is None:
            return
        car=next((c for c in self.cars
                  if c.id==sl.car_id and c.state==CarState.PARKED), None)
        if car is None:
            return
        occ_b=self.occ()
        sl.occupied=False; sl.car_id=None
        self.agent.update(occ_b,sl.idx,+2,self.occ(),"user")
        _plan_exit(car,sl)
        self.msg=f"Slot {sl.idx} freed  →  +2"
        self.msg_t=3.

    def remove_random_car(self):
        candidates=[s for s in self.slots
                    if s.occupied and s.car_id is not None and
                    any(c.id==s.car_id and c.state==CarState.PARKED
                        for c in self.cars)]
        if not candidates: return
        self.remove_car(random.choice(candidates))

    def update(self, dt):
        self.msg_t=max(0.,self.msg_t-dt)
        for sl in self.slots:
            if sl.hi_timer>0:        sl.hi_timer-=dt
            if sl.collision_flash>0: sl.collision_flash-=dt

        dead=[]
        for car in self.cars:
            _move_car(car,dt)
            # Remove pass-by and exiting cars once off screen
            if car.state in (CarState.EXITING,CarState.PASSING) and car.y>HALF_H+130:
                dead.append(car)
        for c in dead: self.cars.remove(c)

        cdead=[]
        for car in self.col_cars:
            _move_col_car(car,dt)
            if car.state==CarState.COL_LEAVE and car.y>HALF_H+130:
                cdead.append(car)
        for c in cdead: self.col_cars.remove(c)

        update_particles(dt)

# ── Movement helpers ──────────────────────────────────────────
def _plan_entry(car,sl):
    rx=ROAD_X+ROAD_W//2; sx,sy=sl.center
    car.wps=[(rx,ENTRY_Y),(rx,sl.lane_y),(sx,sl.lane_y),(sx,float(sy))]
    car.wi=0; car.state=CarState.ENTERING

def _plan_exit(car,sl):
    rx=ROAD_X+ROAD_W//2; sx,sy=sl.center
    car.wps=[(sx,sl.lane_y),(rx,sl.lane_y),(rx,EXIT_Y+130)]
    car.wi=0; car.state=CarState.UNPARKING

def _step(car,dt):
    if car.wi>=len(car.wps): return
    tx,ty=car.wps[car.wi]
    dx,dy=tx-car.x,ty-car.y
    dist=math.hypot(dx,dy); spd=car.speed*60*dt
    if dist<spd+0.5:
        car.x,car.y=tx,ty; car.wi+=1
    else:
        car.x+=dx/dist*spd; car.y+=dy/dist*spd
        tgt=math.degrees(math.atan2(dx,-dy))
        diff=(tgt-car.angle+180)%360-180
        car.angle+=diff*0.18

def _move_car(car,dt):
    if car.state==CarState.PARKED: return
    if car.wi>=len(car.wps):
        if car.state==CarState.ENTERING:
            car.state=CarState.PARKED
        elif car.state==CarState.UNPARKING:
            car.state=CarState.EXITING
        return
    _step(car,dt)

def _move_col_car(car,dt):
    if car.state==CarState.COL_GOING:
        if car.wi>=len(car.wps):
            # Hit! Switch to shake
            car.state=CarState.COL_SHAKE
            car.shake_timer=0.65
            rx=ROAD_X+ROAD_W//2
            car.wps=[(car.x,car.y-55),(rx,car.y-90),(rx,EXIT_Y+130)]
            car.wi=0
        else:
            _step(car,dt)
    elif car.state==CarState.COL_SHAKE:
        car.shake_timer-=dt
        car.shake_ox=random.uniform(-5,5)
        car.shake_oy=random.uniform(-5,5)
        if car.shake_timer<=0:
            car.shake_ox=0; car.shake_oy=0
            car.state=CarState.COL_LEAVE
    elif car.state==CarState.COL_LEAVE:
        if car.wi<len(car.wps):
            _step(car,dt)

# ══════════════════════════════════════════════════════════════
#  FONTS
# ══════════════════════════════════════════════════════════════
F={}
def ft(k): return F[k]

# ══════════════════════════════════════════════════════════════
#  DRAWING HELPERS
# ══════════════════════════════════════════════════════════════
def draw_text(surf,text,fk,color,x,y,center=False,right=False):
    t=ft(fk).render(str(text),True,color)
    rx=x-t.get_width()//2 if center else(x-t.get_width() if right else x)
    surf.blit(t,(rx,y)); return t.get_height()

def card(surf,rect,color=C_CARD,radius=12,border=C_DIVIDER,border_w=1):
    pygame.draw.rect(surf,color,rect,border_radius=radius)
    if border_w: pygame.draw.rect(surf,border,rect,border_w,border_radius=radius)

def section_label(surf,text,x,y,color=C_DIM):
    draw_text(surf,text,"label",color,x,y); return y+22

def divider(surf,x1,y,x2,color=C_DIVIDER):
    pygame.draw.line(surf,color,(x1,y),(x2,y),1)

# ══════════════════════════════════════════════════════════════
#  CAR DRAWING
# ══════════════════════════════════════════════════════════════
def _draw_car(surf, car:Car):
    """Normal car — never shows X."""
    s=pygame.Surface((car.W,car.H),pygame.SRCALPHA)
    pygame.draw.rect(s,car.color,(0,0,car.W,car.H),border_radius=6)
    pygame.draw.rect(s,(200,230,255,170),(3,4,car.W-6,car.H//3),border_radius=4)
    hy=car.H-7
    pygame.draw.rect(s,C_YELLOW,(2,hy,8,5),border_radius=2)
    pygame.draw.rect(s,C_YELLOW,(car.W-10,hy,8,5),border_radius=2)
    rot=pygame.transform.rotate(s,-car.angle)
    surf.blit(rot,rot.get_rect(center=(int(car.x),int(car.y))))

def _draw_col_car(surf, car:Car, anim_t:float):
    """Collision car — X appears only during COL_SHAKE."""
    s=pygame.Surface((car.W,car.H),pygame.SRCALPHA)
    body=car.color
    if car.state==CarState.COL_SHAKE:
        flash=abs(math.sin(car.shake_timer*35))
        body=lc(car.color,C_RED,0.5+0.5*flash)
    pygame.draw.rect(s,body,(0,0,car.W,car.H),border_radius=6)
    pygame.draw.rect(s,(200,230,255,170),(3,4,car.W-6,car.H//3),border_radius=4)
    hy=car.H-7
    pygame.draw.rect(s,C_YELLOW,(2,hy,8,5),border_radius=2)
    pygame.draw.rect(s,C_YELLOW,(car.W-10,hy,8,5),border_radius=2)
    # X only while shaking
    if car.state==CarState.COL_SHAKE:
        pygame.draw.line(s,C_RED,(3,3),(car.W-3,car.H-3),3)
        pygame.draw.line(s,C_RED,(car.W-3,3),(3,car.H-3),3)
    rot=pygame.transform.rotate(s,-car.angle)
    ox=int(car.x+car.shake_ox); oy=int(car.y+car.shake_oy)
    surf.blit(rot,rot.get_rect(center=(ox,oy)))

# ══════════════════════════════════════════════════════════════
#  SLOT DRAWING
# ══════════════════════════════════════════════════════════════
def _draw_slot(surf, sl:Slot, anim_t:float):
    if sl.collision_flash>0:
        flash_t=sl.collision_flash/0.9
        pulse=abs(math.sin(anim_t*18))
        base=lc(C_OCC,C_WHITE,pulse*flash_t*0.7)
        glow=sl.rect.inflate(16,16)
        gs=pygame.Surface((glow.w,glow.h),pygame.SRCALPHA)
        pygame.draw.rect(gs,(*C_RED,int(110*flash_t)),(0,0,glow.w,glow.h),border_radius=16)
        surf.blit(gs,(glow.x,glow.y))
    elif sl.hi_timer>0:
        t=sl.hi_timer/1.8
        base=lc(C_OCC if sl.occupied else C_FREE,C_HIGHLIGHT,min(t*2,1))
        glow=sl.rect.inflate(8,8)
        gs=pygame.Surface((glow.w,glow.h),pygame.SRCALPHA)
        pygame.draw.rect(gs,(*C_HIGHLIGHT,60),(0,0,glow.w,glow.h),border_radius=14)
        surf.blit(gs,(glow.x,glow.y))
    elif sl.occupied:
        base=C_OCC
    else:
        base=C_FREE

    pygame.draw.rect(surf,base,sl.rect,border_radius=10)
    pygame.draw.rect(surf,C_SLOT_BDR,sl.rect,2,border_radius=10)
    draw_text(surf,f"P{sl.idx}","slot_num",C_WHITE,sl.rect.left+10,sl.rect.top+8)
    if abs(sl.last_q)>0.01:
        draw_text(surf,f"Q={sl.last_q:.2f}","small",C_YELLOW,
                  sl.rect.right-6,sl.rect.top+8,right=True)
    if sl.occupied:
        secs=int(time.time()-sl.park_start)
        draw_text(surf,f"{secs}s","body",C_WHITE,
                  sl.rect.centerx,sl.rect.centery-10,center=True)
    status="OCCUPIED" if sl.occupied else "FREE"
    st=ft("small").render(status,True,C_WHITE)
    surf.blit(st,(sl.rect.centerx-st.get_width()//2,sl.rect.bottom-24))

# ══════════════════════════════════════════════════════════════
#  SIMULATION QUADRANT (TL)
# ══════════════════════════════════════════════════════════════
def draw_simulation(surf,sim:Sim,btn_add:pygame.Rect,
                    btn_auto:pygame.Rect,auto_run:bool,anim_t:float):
    surf.fill(C_BG)
    pygame.draw.rect(surf,C_ROAD,(ROAD_X,0,ROAD_W,HALF_H))
    pygame.draw.rect(surf,C_CURB,(ROAD_X-4,0,4,HALF_H))
    pygame.draw.rect(surf,C_CURB,(ROAD_X+ROAD_W,0,4,HALF_H))
    cx=ROAD_X+ROAD_W//2; y=0
    while y<HALF_H:
        pygame.draw.rect(surf,C_DASH,(cx-1,y,3,22)); y+=44

    _draw_gate(surf,ENTRY_Y,"ENTRY",C_GREEN)
    _draw_gate(surf,EXIT_Y,"EXIT",C_RED)

    lpad=18
    lx=LOT_X-lpad
    ltop=min(s.rect.top for s in sim.slots)-lpad
    lx2=max(s.rect.right for s in sim.slots)+lpad
    ly2=max(s.rect.bottom for s in sim.slots)+lpad
    card(surf,pygame.Rect(lx,ltop,lx2-lx,ly2-ltop),C_CARD,radius=14,border=C_DIVIDER)

    for r in range(ROWS):
        row_s=[s for s in sim.slots if s.row==r]
        lny=row_s[0].lane_y
        pygame.draw.line(surf,C_CURB,
            (min(s.rect.left for s in row_s)-8,lny-4),
            (max(s.rect.right for s in row_s)+8,lny-4),2)

    for sl in sim.slots: _draw_slot(surf,sl,anim_t)
    for car in sim.cars: _draw_car(surf,car)
    for car in sim.col_cars: _draw_col_car(surf,car,anim_t)
    draw_particles(surf)

    ag=sim.agent; yh=10
    draw_text(surf,f"Episode  {ag.episode}","body",C_TEXT,8,yh); yh+=26
    draw_text(surf,f"ε = {ag.epsilon:.4f}","body",C_YELLOW,8,yh); yh+=26
    sc=C_GREEN if ag.converged else C_ORANGE
    draw_text(surf,"CONVERGED ✓" if ag.converged else "Learning…","body",sc,8,yh)
    if ag.converged and ag.converged_at_episode:
        yh+=24; draw_text(surf,f"@ ep {ag.converged_at_episode}","small",C_GREEN,8,yh)

    if sim.msg and sim.msg_t>0:
        a=min(1.,sim.msg_t)
        is_col="💥" in sim.msg
        mc=lc(C_BG,C_RED if is_col else C_CYAN,a)
        draw_text(surf,sim.msg,"body",mc,HALF_W//2,HALF_H-110,center=True)

    hint=("AUTO: cars added & removed automatically"
          if auto_run else "MANUAL: click red slot to remove car")
    draw_text(surf,hint,"small",C_ORANGE if auto_run else C_DIM,
              HALF_W//2,HALF_H-88,center=True)

    if not auto_run:
        hov=btn_add.collidepoint(pygame.mouse.get_pos())
        bc=(70,145,235) if not hov else (95,170,255)
        pygame.draw.rect(surf,bc,btn_add,border_radius=12)
        pygame.draw.rect(surf,C_BLUE,btn_add,2,border_radius=12)
        draw_text(surf,"＋  ADD CAR","btn",C_WHITE,
                  btn_add.centerx,btn_add.centery-12,center=True)

    hov2=btn_auto.collidepoint(pygame.mouse.get_pos())
    ac=C_GREEN if auto_run else C_ORANGE
    abg=lc(C_CARD,ac,0.30 if not hov2 else 0.45)
    pygame.draw.rect(surf,abg,btn_auto,border_radius=12)
    pygame.draw.rect(surf,ac,btn_auto,2,border_radius=12)
    lbl="⏸  PAUSE" if auto_run else "▶  AUTO RUN"
    draw_text(surf,lbl,"btn",ac,btn_auto.centerx,btn_auto.centery-12,center=True)

def _draw_gate(surf,y,label,col):
    pygame.draw.rect(surf,col,(ROAD_X-4,y-5,ROAD_W+8,10),border_radius=4)
    pygame.draw.rect(surf,col,(ROAD_X-14,y-22,9,44),border_radius=3)
    t=ft("small").render(label,True,col)
    surf.blit(t,(ROAD_X-16-t.get_width(),y-t.get_height()//2))

# ══════════════════════════════════════════════════════════════
#  STATE PANEL (TR)
# ══════════════════════════════════════════════════════════════
def draw_state_panel(surf,sim:Sim,anim_t:float,scroll:int=0):
    surf.fill(C_PANEL)
    ag=sim.agent; rec=ag.last; pad=28; oy=scroll
    draw_text(surf,"STATE  &  ACTION","heading",C_BLUE,HALF_W//2,18+oy,center=True)
    divider(surf,pad,52+oy,HALF_W-pad)
    y=65+oy

    y=section_label(surf,"PREVIOUS STATE  (before action)",pad,y,C_DIM)
    prev=rec.prev_state if rec else [0]*NUM_SLOTS
    y=_draw_state_grid(surf,prev,-1,pad,y,anim_t); y+=12
    divider(surf,pad,y,HALF_W-pad); y+=16

    y=section_label(surf,"ACTION  (agent decision)",pad,y,C_DIM)
    if rec:
        pc=C_ORANGE if rec.policy=="explore" else C_GREEN
        bt=ft("body").render(f"  {rec.policy.upper()}  ",True,C_BG)
        br=pygame.Rect(pad,y,bt.get_width()+6,bt.get_height()+4)
        pygame.draw.rect(surf,pc,br,border_radius=6); surf.blit(bt,(pad+3,y+2))
        lbl=f"→  Slot P{rec.action}"+("  💥 COLLISION" if rec.collision else "")
        draw_text(surf,lbl,"subheading",C_RED if rec.collision else C_WHITE,br.right+16,y+2)
        y+=40
        rc=C_GREEN if rec.reward>0 else C_RED
        rt=ft("subheading").render(f"Reward  {rec.reward:+.0f}",True,rc)
        rr=pygame.Rect(pad,y,rt.get_width()+20,rt.get_height()+8)
        pygame.draw.rect(surf,lc(C_CARD,rc,0.15),rr,border_radius=8)
        pygame.draw.rect(surf,rc,rr,2,border_radius=8)
        surf.blit(rt,(pad+10,y+4)); y+=48
    else:
        draw_text(surf,"—  No action yet","body",C_DIM,pad,y); y+=36

    divider(surf,pad,y,HALF_W-pad); y+=16
    y=section_label(surf,"CURRENT STATE  (after action)",pad,y,C_DIM)
    curr=rec.next_state if rec else [0]*NUM_SLOTS
    y=_draw_state_grid(surf,curr,rec.action if rec else -1,pad,y,anim_t)
    y+=16; divider(surf,pad,y,HALF_W-pad); y+=14

    free=sum(1 for s in sim.slots if not s.occupied)
    stats=[("FREE",str(free),C_GREEN),("OCCUPIED",str(NUM_SLOTS-free),C_RED),
           ("ε",f"{ag.epsilon:.4f}",C_YELLOW),("EPISODE",str(ag.episode),C_BLUE)]
    cw=(HALF_W-pad*2)//len(stats)
    for i,(k,v,vc) in enumerate(stats):
        cx2=pad+i*cw+cw//2
        draw_text(surf,v,"subheading",vc,cx2,y,center=True)
        draw_text(surf,k,"small",C_DIM,cx2,y+30,center=True)

def _draw_state_grid(surf,state_vec,highlight,x,y,anim_t):
    bw=120; bh=64; gap=16
    for i,v in enumerate(state_vec):
        bx=x+i*(bw+gap); is_hi=(i==highlight); occ=bool(v)
        if is_hi:
            pulse=0.5+0.5*math.sin(anim_t*4)
            base=lc(C_OCC if occ else C_FREE,C_HIGHLIGHT,pulse*0.6)
        else:
            base=C_OCC if occ else C_FREE
        br=pygame.Rect(bx,y,bw,bh)
        card(surf,br,base,radius=10,
             border=C_WHITE if is_hi else C_SLOT_BDR,
             border_w=3 if is_hi else 1)
        draw_text(surf,f"P{i}","body",C_WHITE,bx+bw//2,y+8,center=True)
        draw_text(surf,"1  OCCUPIED" if occ else "0  FREE","small",C_WHITE,
                  bx+bw//2,y+30,center=True)
        if is_hi:
            draw_text(surf,"▲ ACTION","small",C_YELLOW,bx+bw//2,y+bh+4,center=True)
    draw_text(surf,"State vector:  [ "+"  ".join(str(v) for v in state_vec)+" ]",
              "mono",C_CYAN,x,y+bh+26)
    return y+bh+50

# ══════════════════════════════════════════════════════════════
#  Q-TABLE (BL)
# ══════════════════════════════════════════════════════════════
def draw_qtable(surf,ag:Agent,anim_t:float,scroll:int=0):
    surf.fill(C_PANEL)
    pad=28; oy=scroll
    draw_text(surf,"Q - TABLE","heading",C_CYAN,HALF_W//2,18+oy,center=True)
    divider(surf,pad,52+oy,HALF_W-pad)
    q=ag.Q; vmax=float(np.max(q)); vmin=float(np.min(q))
    rec=ag.last
    cur_s =ag.state_idx(rec.prev_state) if rec else 0
    cur_s2=ag.state_idx(rec.next_state)  if rec else 0
    n_states=2**NUM_SLOTS
    col_w=(HALF_W-pad*2)//(NUM_SLOTS+1); row_h=24; table_y=62+oy

    hx=pad+col_w
    draw_text(surf,"STATE  ╲  SLOT","small",C_DIM,pad,table_y+4)
    for a in range(NUM_SLOTS):
        draw_text(surf,f"  P{a}","body",C_BLUE,hx+a*col_w,table_y+4,center=True)
    table_y+=row_h+6; divider(surf,pad,table_y,HALF_W-pad,C_DIVIDER); table_y+=4

    for s_i in range(n_states):
        bits=[(s_i>>(NUM_SLOTS-1-b))&1 for b in range(NUM_SLOTS)]
        label="["+",".join(str(b) for b in bits)+"]"
        is_cur=(s_i==cur_s); is_next=(s_i==cur_s2)
        rr=pygame.Rect(pad,table_y,HALF_W-pad*2,row_h)
        if is_cur:    pygame.draw.rect(surf,(30,50,90), rr,border_radius=4)
        elif is_next: pygame.draw.rect(surf,(20,55,45),rr,border_radius=4)
        lc2=C_BLUE if is_cur else(C_CYAN if is_next else C_DIM)
        sfx=" ← S" if is_cur else(" ← S'" if is_next else "")
        draw_text(surf,label+sfx,"mono",lc2,pad+2,table_y+5)
        for a in range(NUM_SLOTS):
            v=float(q[s_i,a]); cx2=pad+col_w+a*col_w
            cr=pygame.Rect(cx2-col_w//2+3,table_y+1,col_w-6,row_h-2)
            pygame.draw.rect(surf,heatmap_color(v,vmin,vmax),cr,border_radius=4)
            if rec and s_i==cur_s and a==rec.action:
                pulse=0.5+0.5*math.sin(anim_t*5)
                pygame.draw.rect(surf,lc(C_YELLOW,C_WHITE,pulse),cr,2,border_radius=4)
            tc=C_WHITE if v>0 else(C_RED if v<0 else C_DIM)
            draw_text(surf,f"{v:.1f}","mono",tc,cx2,table_y+6,center=True)
        table_y+=row_h
        if (s_i+1)%4==0 and s_i<n_states-1:
            divider(surf,pad,table_y+1,HALF_W-pad,(35,42,62)); table_y+=5

    ly=table_y+10
    draw_text(surf,"█ Negative","small",HM_NEG,pad,ly)
    draw_text(surf,"█ Zero",    "small",C_DIM, pad+110,ly)
    draw_text(surf,"█ Positive","small",HM_POS,pad+210,ly)
    draw_text(surf,"█=S (prev)  █=S' (next)","small",C_DIM,pad+330,ly)

# ══════════════════════════════════════════════════════════════
#  UPDATE PANEL (BR)
# ══════════════════════════════════════════════════════════════
def draw_update_panel(surf,ag:Agent,anim_t:float,scroll:int=0):
    surf.fill(C_PANEL); pad=28; oy=scroll; rec=ag.last
    draw_text(surf,"Q-LEARNING  UPDATE","heading",C_YELLOW,HALF_W//2,18+oy,center=True)
    divider(surf,pad,52+oy,HALF_W-pad)
    y=66+oy
    if rec is None:
        draw_text(surf,"Waiting for first action…","body",C_DIM,
                  HALF_W//2,HALF_H//2,center=True); return

    if rec.collision:
        ban=pygame.Rect(pad,y,HALF_W-pad*2,36)
        pygame.draw.rect(surf,lc(C_CARD,C_RED,0.3),ban,border_radius=8)
        pygame.draw.rect(surf,C_RED,ban,2,border_radius=8)
        draw_text(surf,f"💥 COLLISION PENALTY  →  reward {COLLISION_REW}",
                  "body",C_RED,HALF_W//2,y+8,center=True)
        y+=46

    y=section_label(surf,"BELLMAN UPDATE RULE",pad,y,C_DIM)
    parts=[("Q(s,a)",C_BLUE),("  =  ",C_TEXT),("Q(s,a)",C_DIM),("  +  ",C_TEXT),
           ("α",C_PURPLE),("·[",C_TEXT),
           ("r",C_GREEN if rec.reward>0 else C_RED),(" + ",C_TEXT),
           ("γ",C_PURPLE),("·max Q(s',a')",C_CYAN),(" - ",C_TEXT),
           ("Q(s,a)",C_DIM),("]",C_TEXT)]
    fx=pad
    for txt,col in parts:
        t=ft("formula").render(txt,True,col); surf.blit(t,(fx,y)); fx+=t.get_width()
    y+=38

    y=section_label(surf,"SUBSTITUTED VALUES",pad,y,C_DIM)
    sub=[("Q(s,a)",C_BLUE),("  =  ",C_TEXT),(f"{rec.q_old:.4f}",C_DIM),
         ("  +  ",C_TEXT),(f"{ALPHA}",C_PURPLE),("·[",C_TEXT),
         (f"{rec.reward:+.1f}",C_GREEN if rec.reward>0 else C_RED),(" + ",C_TEXT),
         (f"{GAMMA}",C_PURPLE),(f"·{rec.best_next:.4f}",C_CYAN),
         (" - ",C_TEXT),(f"{rec.q_old:.4f}",C_DIM),("]",C_TEXT)]
    fx=pad
    for txt,col in sub:
        t=ft("formula").render(txt,True,col); surf.blit(t,(fx,y)); fx+=t.get_width()
    y+=38

    y=section_label(surf,"STEP-BY-STEP BREAKDOWN",pad,y,C_DIM)
    steps=[
        ("TD Target","r  +  γ·max Q(s',a')",
         f"=  {rec.reward:+.1f}  +  {GAMMA}×{rec.best_next:.4f}  =  {rec.td_target:.4f}",C_CYAN),
        ("TD Error","TD_target  −  Q_old",
         f"=  {rec.td_target:.4f}  −  {rec.q_old:.4f}  =  {rec.td_error:+.4f}",C_ORANGE),
        ("New Q Value","Q_old  +  α × TD_error",
         f"=  {rec.q_old:.4f}  +  {ALPHA}×({rec.td_error:+.4f})  =  {rec.q_new:.4f}",C_YELLOW),
    ]
    for title,fs,rs,col in steps:
        cr=pygame.Rect(pad,y,HALF_W-pad*2,66)
        card(surf,cr,lc(C_CARD,col,0.08),radius=10,border=lc(C_DIVIDER,col,0.4),border_w=1)
        pygame.draw.rect(surf,col,(pad,y+6,4,54),border_radius=2)
        draw_text(surf,title,"body",col,pad+14,y+8)
        draw_text(surf,fs,"small",C_DIM,pad+14,y+28)
        if title=="New Q Value":
            pulse=0.5+0.5*math.sin(anim_t*3.5)
            draw_text(surf,rs,"subheading",lc(C_YELLOW,C_WHITE,pulse),pad+14,y+44)
        else:
            draw_text(surf,rs,"subheading",C_WHITE,pad+14,y+44)
        y+=76

    y+=8; divider(surf,pad,y,HALF_W-pad); y+=14
    dq=rec.q_new-rec.q_old; dqc=C_GREEN if dq>=0 else C_RED
    draw_text(surf,f"ΔQ = {dq:+.5f}","subheading",dqc,pad,y); y+=30
    bb=pygame.Rect(pad,y,HALF_W-pad*2,16)
    pygame.draw.rect(surf,C_CARD,bb,border_radius=8)
    bw=int(min(abs(dq)/max(abs(dq),10),1.)*(HALF_W-pad*2))
    if bw>0: pygame.draw.rect(surf,dqc,pygame.Rect(pad,y,bw,16),border_radius=8)
    y+=28

    y=section_label(surf,"RECENT HISTORY",pad,y,C_DIM)
    cols_h=[("Ep","right",50),("Slot","center",60),("Policy","left",90),
            ("r","center",55),("Q_old","right",90),("Q_new","right",90),("ΔQ","right",90)]
    hx2=pad
    for lbl2,align,cw in cols_h:
        if align=="center":  draw_text(surf,lbl2,"small",C_DIM,hx2+cw//2,y,center=True)
        elif align=="right": draw_text(surf,lbl2,"small",C_DIM,hx2+cw,y,right=True)
        else:                draw_text(surf,lbl2,"small",C_DIM,hx2,y)
        hx2+=cw
    y+=18; divider(surf,pad,y,HALF_W-pad,C_DIVIDER); y+=4

    for i,r in enumerate(ag.history):
        if y+20>HALF_H*2-10: break
        fade=1.-i*0.13
        tc =lc(C_PANEL,C_TEXT,fade)
        dc =lc(C_PANEL,C_GREEN if r.q_new-r.q_old>=0 else C_RED,fade)
        pc =lc(C_PANEL,C_ORANGE if r.policy=="explore" else C_GREEN,fade)
        rc2=lc(C_PANEL,C_GREEN if r.reward>0 else C_RED,fade)
        if r.collision:
            pygame.draw.rect(surf,(55,12,12),
                             pygame.Rect(pad,y,HALF_W-pad*2,18),border_radius=3)
        row_data=[(str(r.ep),"right",tc),(f"P{r.action}","center",tc),
                  (r.policy,"left",pc),(f"{r.reward:+.0f}","center",rc2),
                  (f"{r.q_old:.3f}","right",tc),(f"{r.q_new:.3f}","right",tc),
                  (f"{r.q_new-r.q_old:+.3f}","right",dc)]
        hx2=pad
        for j,(txt,align,col) in enumerate(row_data):
            cw=cols_h[j][2]
            if align=="center":  draw_text(surf,txt,"mono",col,hx2+cw//2,y,center=True)
            elif align=="right": draw_text(surf,txt,"mono",col,hx2+cw,y,right=True)
            else:                draw_text(surf,txt,"mono",col,hx2,y)
            hx2+=cw
        y+=20

# ══════════════════════════════════════════════════════════════
#  GRID OVERLAY
# ══════════════════════════════════════════════════════════════
def draw_grid(screen):
    c=(38,46,68)
    pygame.draw.line(screen,c,(HALF_W,0),(HALF_W,H),2)
    pygame.draw.line(screen,c,(0,HALF_H),(W,HALF_H),2)
    chips=[(4,4,"SIMULATION",C_DIM),(HALF_W+4,4,"STATE & ACTION",C_DIM),
           (4,HALF_H+4,"Q-TABLE",C_DIM),(HALF_W+4,HALF_H+4,"UPDATE STEPS",C_DIM)]
    for cx2,cy2,lbl,col in chips:
        t=F["chip"].render(f" {lbl} ",True,col)
        r=pygame.Rect(cx2,cy2,t.get_width()+4,t.get_height()+2)
        pygame.draw.rect(screen,(22,28,44),r,border_radius=4)
        pygame.draw.rect(screen,(45,55,78),r,1,border_radius=4)
        screen.blit(t,(cx2+2,cy2+1))

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
def main():
    pygame.init()
    screen=pygame.display.set_mode((W,H))
    pygame.display.set_caption("Q-Learning Parking Lot  |  ESC = quit")
    clock=pygame.time.Clock()

    F["heading"]    = pygame.font.SysFont("Consolas",22,bold=True)
    F["heading_lg"] = pygame.font.SysFont("Consolas",30,bold=True)
    F["subheading"] = pygame.font.SysFont("Consolas",18,bold=True)
    F["body"]       = pygame.font.SysFont("Consolas",16)
    F["formula"]    = pygame.font.SysFont("Consolas",17,bold=True)
    F["slot_num"]   = pygame.font.SysFont("Consolas",18,bold=True)
    F["label"]      = pygame.font.SysFont("Consolas",13,bold=True)
    F["small"]      = pygame.font.SysFont("Consolas",13)
    F["mono"]       = pygame.font.SysFont("Consolas",13)
    F["chip"]       = pygame.font.SysFont("Consolas",11,bold=True)
    F["btn"]        = pygame.font.SysFont("Consolas",19,bold=True)
    F["icon"]       = pygame.font.SysFont("Segoe UI Emoji",48)

    TL=screen.subsurface(pygame.Rect(0,      0,      HALF_W,HALF_H))
    TR=screen.subsurface(pygame.Rect(HALF_W, 0,      HALF_W,HALF_H))
    BL=screen.subsurface(pygame.Rect(0,      HALF_H, HALF_W,HALF_H))
    BR=screen.subsurface(pygame.Rect(HALF_W, HALF_H, HALF_W,HALF_H))

    agent=Agent(); sim=Sim(agent)
    btn_add  = pygame.Rect(60,  HALF_H-62, 170, 44)
    btn_auto = pygame.Rect(250, HALF_H-62, 180, 44)

    scroll_TR=0; scroll_BL=0; scroll_BR=0; SCROLL_SPEED=30
    auto_run=False; auto_timer=0.; auto_remove_t=0.
    anim_t=0.

    while True:
        dt=clock.tick(FPS)/1000.; anim_t+=dt

        if auto_run:
            auto_timer+=dt; auto_remove_t+=dt
            if auto_timer>=AUTO_ACTION_INTERVAL:
                auto_timer=0.; sim.add_car()
            if auto_remove_t>=AUTO_REMOVE_AFTER:
                auto_remove_t=0.; sim.remove_random_car()

        for ev in pygame.event.get():
            if ev.type==pygame.QUIT: pygame.quit(); sys.exit()
            if ev.type==pygame.KEYDOWN and ev.key==pygame.K_ESCAPE:
                pygame.quit(); sys.exit()
            if ev.type==pygame.MOUSEBUTTONDOWN:
                mx,my=ev.pos
                if ev.button==1:
                    if mx<HALF_W and my<HALF_H:
                        lx,ly=mx,my
                        if btn_auto.collidepoint(lx,ly):
                            auto_run=not auto_run; auto_timer=0.; auto_remove_t=0.
                        elif not auto_run and btn_add.collidepoint(lx,ly):
                            sim.add_car()
                        elif not auto_run:
                            for sl in sim.slots:
                                if sl.rect.collidepoint(lx,ly) and sl.occupied:
                                    sim.remove_car(sl); break
                elif ev.button==4:
                    if mx>HALF_W and my<HALF_H:    scroll_TR+=SCROLL_SPEED
                    elif mx<HALF_W and my>HALF_H:  scroll_BL+=SCROLL_SPEED
                    elif mx>HALF_W and my>HALF_H:  scroll_BR+=SCROLL_SPEED
                elif ev.button==5:
                    if mx>HALF_W and my<HALF_H:    scroll_TR-=SCROLL_SPEED
                    elif mx<HALF_W and my>HALF_H:  scroll_BL-=SCROLL_SPEED
                    elif mx>HALF_W and my>HALF_H:  scroll_BR-=SCROLL_SPEED

        scroll_TR=max(-600, min(200,scroll_TR))
        scroll_BL=max(-1200,min(200,scroll_BL))
        scroll_BR=max(-900, min(200,scroll_BR))

        sim.update(dt)
        draw_simulation(TL,sim,btn_add,btn_auto,auto_run,anim_t)
        draw_state_panel(TR,sim,anim_t,scroll_TR)
        draw_qtable(BL,agent,anim_t,scroll_BL)
        draw_update_panel(BR,agent,anim_t,scroll_BR)
        draw_grid(screen)
        pygame.display.flip()

if __name__=="__main__":
    main()
