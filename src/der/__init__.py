"""Directional Extrusion Residual (DER): a mechanistically interpretable model for the
cell-specific insulation-score deviation from the cross-cell consensus M0.

The cell-specific deviation is read out as the DIFFERENCE in a differentiable loop-extrusion
operator applied to (a) the target cell's directional CTCF/cohesin barrier configuration and
(b) the source-consensus configuration. The same mechanism that produces the prediction (P)
is the loop-extrusion biology (B) and the interpretability handle (read barriers / perturb
CTCF-RAD21) (I).
"""
