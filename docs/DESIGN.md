# How it works

```
targets + obstacles
      │  choose_stance()            where to stand, which hand
      ▼
FootstepPlanner (A*)                alternating left/right foot poses
      ▼
Gait                                timed contact schedule + reference ZMP
      ▼
PreviewController (Kajita)          reference centre-of-mass (CoM) motion
      ▼
step timing + WalkingMPC            100 Hz: ZMP now, where and when to step next
      ▼
WholeBodyController (QP)            500 Hz: 29 joint torques
      ▼
MuJoCo                              full G1 dynamics and contacts
```

Everything below the planner runs in closed loop on the simulated state. There is one
simulation from the first step to the last reach.

## Footstep planning: `planning/footsteps.py`

- **State:** stance-foot pose on a 3 cm × 3 cm × 15° lattice, plus which foot it is. Successors
  are snapped to the lattice, so nodes are never merged approximately.
- **Cost:** a constant per step + body displacement + turning.
- **Heuristic:** the same cost for the straight line to the goal. Body displacement obeys the
  triangle inequality, so the heuristic is admissible and consistent. A test checks every
  action, and another checks A* against Dijkstra.
- **Speed:** the default inflates the heuristic by 1.2, which bounds the plan at 20 % above
  optimal. `epsilon=1` gives the optimum.
- **Collision:** the landing foot, the swept swing foot, and the body (tall obstacles only).

## Reference motion: `walking/preview.py`

The cart-table model `p = x - (z_c/g)·ẍ` with CoM jerk as input, solved as an LQR with integral
action and a 1.6 s preview of future ZMPs. The CoM starts moving *before* the ZMP reference
does. Preview control has no constraints, so its output is only a reference.

## Balance: `walking/mpc.py`, `walking/timing.py`

The MPC optimises 28 piecewise-constant ZMPs (1.4 s) and up to three future footholds. Future
support constraints are written relative to the *variable* footholds, so the solver can trade
moving the ZMP against moving the foot. Footholds are bounded by leg reach and by linearised
obstacle clearance.

The balance error (the divergent component of motion, `ξ = c + ċ/ω`) grows by `e^(ωT)` during a
step of length `T`. With ω ≈ 3.8 rad/s that is a factor of about four in 0.38 s, so *when* the
foot lands matters as much as *where*. `timing.py` picks the remaining step time that leaves
the smallest error no reachable foothold can absorb.

A shove also leaves the body spinning. Stopping a spin `L` needs a contact moment, which
shifts the effective ZMP and costs braking, much like an extra CoM velocity of `ω²L/(mg)`.
The step planner adds that velocity, so the first catching step is already wide enough.

The hardest shove is towards the leg in the air just before it lands: the foot then comes
down inside the balance point. What fixed it was accounting for the spin, handing over weight
faster (20 ms of double support), allowing quicker steps (0.20 s) and wider ones (0.60 m).

After an off-plan landing, the rest of the plan shifts with the robot and returns gradually,
adding steps if needed.

## Whole-body control: `control/wbc.py`

One QP over 35 accelerations and up to 24 contact-force components:

- **Hard constraints:** floating-base dynamics, stance feet stay put, friction pyramids,
  unilateral contact, torque limits.
- **Soft constraints:** joint limits.
- **Weighted tasks:** CoM, swing foot, pelvis and torso orientation, hands, posture, angular
  momentum.

**The CoM weight has to dominate.** With comparable weights, throwing the swing leg forward
pushed the CoM the wrong way: the MPC asked for -1.5 m/s² and the QP delivered +3. Raising the
CoM weight fixed the largest single cause of falls.

`Jdot·qdot` terms come from MuJoCo's recursive algorithms evaluated at zero acceleration, and
are tested against finite differences.

## Assumptions

- The controller reads the true simulated state. There is no estimator and no sensor noise.
- Joint torques are applied directly, without motor dynamics or delay.
- The ground is flat, and obstacle positions are known.
- Obstacles are cylinders.
