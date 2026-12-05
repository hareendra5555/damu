# Damu draft contour report

**Status:** `DRAFT_READY_FOR_PHYSICIAN_REVIEW`  
**Providers:** reasoner `offline:rule-based`, localiser `offline:classical-cad`

> DRAFT contours for physician review only. Not approved for clinical use.

Registration: rigid, NCC(body) 0.83

## Report findings

| id | target | organ | side | sub-site | size (mm) |
|---|---|---|---|---|---|
| F1 | yes | liver | right | segment 7 | 44 x 38 x 40 |
| F2 | no | liver | left | segment 3 | 12 |

## DRAFT_GTV1 - DRAFT_READY

Finding: There is a 4.4 x 3.8 x 4.0 cm hypoattenuating, heterogeneously enhancing mass in hepatic segment 7 of the right lobe (series 2, image 89)

Adjudication: candidate `C5` (confidence 0.95): Highest-scoring consistent candidate (0.96): right, 44x38x35 mm, 10 slices.

Volume 33.88 cc; extent [43.8, 38.8, 39.0] mm; max axial diameter 44.0 mm; reported [44.0, 38.0, 40.0] mm; side right; refined on planning CT: False

- note: lesion poorly conspicuous on planning CT (CNR 1.2 < 3.0); registered diagnostic contour kept
- review by offline:rule-based: acceptable=True 
- review by offline:classical-cad: acceptable=None visual review not performed (offline mode)

Timings (s): {'load': 0.28, 'report_parse': 0.0, 'anatomy': 1.83, 'registration': 11.41, 'target_F1': 2.32}
