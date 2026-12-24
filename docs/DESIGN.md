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

Everything below the planner runs in closed loop. There is one simulation from the first step to
the last reach. The state is either the true one or, for a realistic robot, an estimate from
noisy and delayed sensors.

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

## An imperfect robot: `realism.py`, `estimator.py`

The controller keeps its nominal model. `Reality.sample(seed)` decides what it is really
connected to:

| What | Range on a random robot |
|---|---|
| Sensor and command delay | 2 to 4 ms, and 0 to 4 ms |
| Motor torque lag / strength per joint | 1 to 5 ms / ±7 % |
| Mass per link, torso payload, torso CoM | ±7 %, -1 to +2 kg, ±15 mm per axis |
| Sole friction coefficient | 0.45 to 1.0 |
| Joint friction, rotor inertia | ±50 %, ±20 % |
| Encoders | 0.5 mrad noise, 3 mrad calibration error (standard deviations) |
| IMU | gyro and accelerometer noise and bias, 5 mrad tilt bias, drifting heading |

- **State estimation:** a Kalman filter fuses leg kinematics of the feet on the ground with the
  accelerometer. Contact forces are inferred from joint torques, since the G1 has no foot force
  sensors.
- **Delay:** the estimate is predicted forward with the last commanded acceleration.
- **Motor interface:** like the real drives, each motor gets a torque plus a joint target with
  gains, and closes that loop itself, without the delay. The RL baseline uses the same
  interface.
- **Late contact:** if a foot has not landed when planned, the robot keeps its weight on the
  other one instead of stepping into a hole. This removed most falls.
- **Unknown balance point:** a wrong mass distribution shows up as a constant balance error,
  which the controller learns while walking (time constant 1 s).

## Seeing the ground: `perception.py`, `planning/terrain.py`

A simulated depth camera in the head (modelled on the G1's RealSense D435, with noise and
dropouts) takes ten images per second. They are fused into a 2.5 cm height map: each cell is a
small Kalman filter that also tracks how much it can be trusted.

- **Footholds:** a foot may land where the ground under the whole sole is flat to 8 mm, plus what
  the map's uncertainty allows. A ledge of 1 cm is already too much: half of the sole then hangs
  in the air, and the foot tips when the balance needs that half. Unseen ground cannot rule out
  a plan, because the camera will look before the foot gets there.
- **Planning:** the same A*, with extra cost for climbing, roughness and landing near an edge.
- **Replanning:** when new images invalidate a coming foothold, the remaining steps are planned
  again in mid-stride, preferring to start in the direction the robot is already moving.
- **Balance:** the MPC first picks the footholds that are best for balance. Only if one of them
  is on an edge or an obstacle does it compare the free patches around it, one QP each, and take
  the cheapest. The patches stay the same during a step and moving the target has a price, so the
  foot does not chase a new landing spot every few milliseconds. The patches cover all the free
  ground in reach (on a narrow tread that takes about 30 of them), and after a hard shove they
  are looked for around the spot the robot needs, not around its old plan.
- **Swing:** the foot rises before it moves over a riser and lowers only after its heel has
  passed an edge. That is checked for the real foot, which trails its reference by a few
  centimetres. Safety margins count when choosing the landing spot, not here, or the foot would
  hover beside an obstacle while the balance runs away. The foot steps over low things only:
  brushing past a table does not make it kick up. Early contact is believed only if the foot can
  be near the ground.
- **Toes hang on high steps.** The ankle of a trailing foot runs out of bend if the foot is kept
  level, and the foot then crosses obstacles about 5 cm lower than planned. The controller works
  out from the leg geometry how far the toes must point down to keep the ankle free.

With the camera on, neither planner nor controller is told about obstacles or terrain. Target
positions are given, as seen from the robot with 5 mm noise.

## Picking things up: `hands.py`, `delivery.py`

The model gets Unitree's three-finger Dex3 hands. The whole-body controller still commands 29
joints. The 14 finger motors have their own torque-limited controller, which sets grip force.

1. Walk to a stance from which one hand reaches the object.
2. Approach with a level hand from behind, close two fingers around the front and the thumb
   from behind, lift, and pull back clear of the stand.
3. Check that the fingers stopped early: closing fully means an empty hand.
4. Walk with the arm held still. The object's weight is not modelled: the arm keeps the extra
   effort it needed at pickup, and the learned balance offset absorbs the rest. The planner keeps
   the object and the hand clear of anything they could hit. If that leaves no way, for example
   because the destination is higher, the robot raises the object and looks again.
5. Above the destination, turn the hand until the *object* is upright, since it
   can swing far over in the hand while walking. Aim its underside, lower it, let go. Take the
   palm off sideways before pulling back, or the hand knocks the object over.

Step 5 mattered most: aiming the hand instead of the object made most objects topple.

## Ramps, loose stones and soft ground: `softground.py`, `walking/softness.py`

- **Slopes:** where the ground under the sole is not level, a plane is fitted to it. If the plane
  is below 15 degrees and the ground follows it, it is a foothold, and the foot turns to the slope
  while it swings. The friction limits of the whole-body controller turn with it.
- **No foot on a crest:** a ridge under the middle of the sole looks like a small unevenness, but
  the foot rocks on it. The map is noisy, so the test compares averages of the middle and the ends
  of the sole. A dip in the middle is fine, because heel and toes carry.
- **Short strides on steep ground:** the slope uses up grip, and so does catching the body at
  every step, in proportion to the stride (from the pendulum equation). The sum is kept below
  0.32, which leaves room for swaying sideways. Level ground allows the full stride, 12 degrees
  about half of it. Before this rule, a robot with soles of friction 0.46 slid 7 cm downhill in one
  step.
- **Loose stones** move when they are stepped on. The map shows the larger ones, and the plan
  prefers the smoother spots. The rest is absorbed by the balance controller.
- **Feeling soft ground:** the camera cannot see softness. When a foot takes over the weight, the
  controller compares how far it sinks against the other foot with the load that moves between
  them, both from joint sensors only. Until the first such reading on a new surface it is careful.
  A foot that still settles can look the same on hard ground. So only weight moving onto the new
  foot counts, and the more weight has moved, the more a reading changes the impression. Before
  that, every third step on hard ground felt soft for a moment. On a new surface, earlier steps
  count for less until both feet are on it. Otherwise the robot remembers what it measured until
  a step feels firm: forgetting after two steps without a clear reading made it walk as if on
  hard ground, and fall. A foot that tips over is only a hint of soft ground, because a stretched
  leg can tip it too, so alone it fades quickly.
- **Knowing its own height:** the state estimate takes a planted foot as fixed at the height of
  the mapped ground. On soft ground the foot is really a centimetre lower, and with every step the
  estimate climbed that much, up to 9 cm over one patch. The map then showed a step that was not
  there. Now half of the measured sinking is subtracted (half, because one foot rises while the
  other sinks), which leaves 1 to 5 cm.
- **Balance on soft ground:** a sole on springs tilts when it is loaded off centre, and beyond the
  middle third of its width one edge comes loose. So on soft ground the ankles may only use the
  middle, and nearly all balancing has to come from the next step: the MPC holds less to the
  planned footholds and also weighs the balance error at every moment instead of only at the end
  of its horizon. Otherwise it keeps leaving the correction to a later step.

The soft patch in the simulator is a bed of 32 damped springs under each sole that only push,
with friction that sticks and slips. MuJoCo's own soft contacts let a standing foot creep about
10 cm/s sideways, which real ground does not do. On springs a foot starts to rock unless something
damps it, so there the ideal robot also gets the damping of the motor drives and the 6 ms smoothing
of the foot forces that the imperfect robots always have.

## Changes to the simulated robot

- **Solid soles.** The original model touches the ground with four points per foot and nothing in
  between, so a foot whose toes were 1 cm past a step edge tipped over the edge. Each sole now also
  has a thin box, 1 mm above the points. On flat ground the points still carry the foot.
- **Firm grip.** Scenes with an object or a ramp use MuJoCo's recommended contact settings for
  grasping (elliptic friction cones, `impratio` 10). With the defaults, a held can creeps out of
  the hand, and on a 12 degree ramp the standing foot slides down at 12 mm/s, although the
  friction would hold it twice over. The robot cannot feel that, so its position estimate went
  wrong by up to 5 cm, and it stepped onto the ridge of the ramp instead of past it.
- **Knees never straighten fully** (a limit in the controller). The model's knee can bend slightly
  backwards, and a leg that got there could no longer lift its foot.

## Assumptions

- The plant is still a simulator. Contacts, motor heat, cable drag, structural flex and camera
  artefacts such as motion blur or reflective floors are simplified or missing.
- The object and its destination are localised by an ideal detector with 5 mm noise.
- Objects are upright cylinders of 5 to 7 cm diameter and up to 0.6 kg, on clear stands.
- Ramps are straight, up to 12 degrees in the benchmark. Soft ground is elastic: feet leave no
  prints, and nothing flows as in deep sand or mud. It gives 20 to 120 kN/m, which means a foot
  sinks 3 to 17 mm under the weight of the robot.
- The ideal-robot benchmarks (`push`, `walking`, `missions`) read the true simulated state.
