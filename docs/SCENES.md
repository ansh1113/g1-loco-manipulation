# Scenes and robots

What the words in the results mean, and how to see any of it yourself.

## Scenes

A **scene** is one randomly generated test setup: where the obstacles stand, how high the steps
are, where the can is. A **seed** is the number that generates it, so seed 3003 is the same scene
on every computer. The benchmarks use seeds 7000 to 7023 of each kind, which were never used for
tuning or debugging. When a benchmark shows something to fix, the next one uses new seeds. These
are the first four:

![Sixteen benchmark scenes: missions, terrain, grounds and delivery](media/scenes.png)

Orange discs are low obstacles, which the robot may step over. Tall red cylinders are stands or
pillars, which it has to walk around. The green patch is soft: feet sink into it, and the robot is
not told.

## Robots

An **ideal robot** is the simulated G1 exactly as the controller believes it to be, with perfect
sensors.

A **random robot** is the same G1 with things wrong that the controller is not told about: wrong
masses, a shifted balance point, weaker or stronger motors, slippery or sticky soles, delays, and
noisy sensors. Each seed gives a different one. These are the 24 used in the scene
benchmarks (the push benchmark uses 3000 to 3063):

![How mass, friction, delay, motor lag, balance point and motor strength differ per robot](media/robots.png)

[`DESIGN.md`](DESIGN.md) lists every range.

## What the robot sees

The simulated camera in the head measures **depth** only: 88 x 56 distances, ten times a second.
It has no colour, just like the depth stream of the real G1's camera. From these images the robot
builds a map of ground heights, and plans its steps on that map.

![Climbing stairs, with depth camera, height map, foot loads and balance](media/course.gif)

- **Depth camera:** dark is near, light is far. Grey pixels have no reading. Larger grey
  shapes are the robot's own arms and legs or the can, which it leaves out of the map.
- **Height map:** seen from above, walking upwards. Filled rectangles are its feet, outlined ones
  are planned steps. Grey ground has not been seen yet.
- **Load on each foot:** estimated from the joint torques, since the G1 has no force sensors in
  its feet. The two feet take turns, and the load peaks when a foot lands.
- **Balance:** the cross is where the controller pushes against the ground. It can only be
  within or between the feet that carry weight (filled). The dot is the centre of mass.

Everything outside the third-person view is the robot's own data, with all its noise. The full
videos are [`course.mp4`](media/course.mp4) and [`delivery.mp4`](media/delivery.mp4).

Two things are still given to the robot rather than recognised in the images: where its target
is, and where the can is, both with 5 mm noise.

## Watch any scene

```bash
g1loco course --seed 3001 --realistic --dashboard slabs.mp4
g1loco course --ground soft --seed 5002 --realistic --dashboard soft.mp4  # or ramp, stones
g1loco deliver --seed 3003 --realistic --dashboard delivery.mp4
```

Without `--realistic` you get the ideal robot. With `--video` instead of `--dashboard` you get
only the third-person view.
