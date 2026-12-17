---
doc_id: quality_procedures
product: all
title: Quality procedures for camera inspection
synthetic: true
---
> SYNTHETIC DOCUMENT written for the Industrial Defect Copilot demo. Not from a real factory.

## QP-01 When the system flags a part
Remove the flagged part and place it in the red quarantine box. Do not re-feed it. Record the defect in the
inspection log. If the part looks fine to you, still quarantine it and mark it "operator disagrees" so the
quality engineer can review it; this feedback is used to tune the system.

## QP-02 Severity and escalation
Low: cosmetic and reworkable (for example a stain that can be cleaned): log it, no escalation.
Medium: functional risk on one part: inform the shift leader.
High: safety-relevant or affects many parts (cracks, thread damage, bent parts): stop the line and call the
quality engineer.

## QP-03 Recurring defects
If the same defect type is flagged three times within eight hours on one line, stop the line and start a root
cause analysis (5 Whys) with maintenance. Restart only after the shift leader signs off.

## QP-04 Re-calibrating the inspection threshold
Use at least 50 recent normal images from the same line, with current lighting and material. Calibrate on images
not used to build the model. Re-check the threshold after a lighting change, a camera move or a new material batch.

## QP-05 Onboarding a new product or line
Collect at least 5 to 20 normal images of the new product. Run the adaptation and check the accuracy report
on held-out images. The new model is used only after a quality engineer approves it; keep the approval record.

## QP-06 Human approval for model changes
Any change to the inspection model or its threshold needs approval by a quality engineer. The system may suggest
a change but never applies it on its own. Every change is logged with who approved it and when.

## QP-07 Records
Keep inspection logs, quarantine decisions and model approval records for three years.
