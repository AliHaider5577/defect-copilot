---
doc_id: manual_metal_nut
product: metal_nut
title: Metal nut line - maintenance and quality manual
synthetic: true
---
> SYNTHETIC DOCUMENT written for the Industrial Defect Copilot demo. Not from a real factory.

## MN-00 Line overview
The metal nut line has four stations: coil feed, stamping press (progressive die), vibratory bowl feeder that
orients the nuts, and the transfer conveyor to the camera inspection cell. Parts are photographed from above,
flat face down. Typical output is 60 parts per minute.

## MN-01 Bent nut
Symptoms: one tab or part of the outer edge is bent, the outline is no longer symmetric.
Likely causes, most frequent first: worn or chipped stamping die; press ram misaligned after a die change;
a part jammed in the transfer gripper and was squeezed.
Checks: inspect the die cutting edges for chips; measure press parallelism with the dial gauge; look for
jam marks on the transfer gripper fingers.
Corrective actions: replace or regrind the die insert; re-align the press ram (procedure P-14); clear the
jam and replace gripper fingers if deformed. Quarantine the last 200 parts.

## MN-02 Discoloured or stained nut
Symptoms: a patch with a different tint, the shape is normal.
Likely causes: lubricant or coolant residue left after stamping; oxidation when parts wait in humid storage;
heat discoloration if the tempering oven runs above set point.
Checks: check the wash station nozzles and detergent level; read the storage humidity log; compare the
tempering oven temperature with the set point.
Corrective actions: clean the wash nozzles and top up detergent; move parts to the dry store; re-calibrate the
oven thermocouple. Stained parts can be re-washed once.

## MN-03 Flipped nut (upside down)
Symptoms: the whole nut lies upside down, so the wrong face is visible; there may be no local mark.
Likely causes: worn orientation tooling in the vibratory bowl feeder; feeder amplitude set too high so parts
jump past the orientation step; the orientation sensor at the feeder exit is dirty or disabled.
Checks: inspect the bowl track and orientation wiper for wear; read the feeder amplitude on the controller;
test the orientation sensor with a known flipped part.
Corrective actions: replace the orientation wiper; reduce the feeder amplitude to the reference value; clean
and re-enable the orientation sensor. Flipped parts are not defective as material: re-feed them.

## MN-04 Scratched nut
Symptoms: a thin bright or dark line on the metal surface, the shape is normal.
Likely causes: worn guide rail on the transfer conveyor; metal chips on the conveyor belt; worn rubber pads on
the transfer gripper.
Checks: run a finger test along the guide rail for burrs; inspect the belt for chips under a lamp; check the
gripper pads for exposed metal.
Corrective actions: deburr or replace the guide rail; vacuum the conveyor and fix the chip extraction;
replace the gripper pads (every 400 operating hours).

## MN-05 Reference settings
Press force 180 kN. Feeder amplitude 62 percent. Tempering oven 450 C. Gripper pad change every 400 hours.
Die regrind every 250,000 strokes.
