"""Project Damu - multimodal assistant that drafts GTV contours for radiotherapy planning.

Inputs : diagnostic (radiology) CT + radiology report (PDF/text) + radiation-oncology planning CT
Output : DICOM RT Structure Set with DRAFT tumour contours on the planning CT

Model fusion:
  * Claude  - reads the report, adjudicates image candidates against the report, final QA reasoning
  * Gemini  - localises lesions on rendered CT slices (bounding boxes), visual QA of overlays
  * Deterministic imaging code - registration, 3D segmentation, geometry, DICOM I/O

Every output is an UNAPPROVED draft that must be reviewed and edited by the treating
radiation oncologist. Damu is a research prototype, not a medical device.
"""

__version__ = "0.2.0"
