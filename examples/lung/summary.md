# Damu draft contour report

**Status:** `DRAFT_READY_FOR_PHYSICIAN_REVIEW`  
**Providers:** reasoner `offline:rule-based`, localiser `offline:classical-cad`

> DRAFT contours for physician review only. Not approved for clinical use.

Registration: rigid, NCC(body) 0.83

## Report findings

| id | target | organ | side | sub-site | size (mm) |
|---|---|---|---|---|---|
| F1 | yes | lung | right | right lower lobe, posterior basal segment | 32 x 28 x 30 |
| F2 | no | lung | left | left upper lobe | 7 |

## DRAFT_GTV1 - DRAFT_READY

Finding: Lungs: There is a 3.2 x 2.8 x 3.0 cm lobulated, spiculated soft tissue mass in the right lower lobe, posterior basal segment (series 2, image 57)

Adjudication: candidate `C1` (confidence 0.95): Highest-scoring consistent candidate (0.97): right, 33x29x30 mm, 9 slices.

Volume 13.75 cc; extent [31.2, 27.5, 30.0] mm; max axial diameter 32.9 mm; reported [32.0, 28.0, 30.0] mm; side right; refined on planning CT: True

- review by offline:rule-based: acceptable=True 
- review by offline:classical-cad: acceptable=None visual review not performed (offline mode)

Timings (s): {'load': 0.34, 'report_parse': 0.0, 'anatomy': 1.86, 'registration': 10.6, 'target_F1': 2.05}
