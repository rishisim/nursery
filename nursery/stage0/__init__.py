"""Regime A Stage 0 raw data check utilities (no model training).

Covers:
1. Redivis BabyView IMU v1.0 <-> Databrary Vol. 1882 join, coverage audit,
   and deterministic owner-private Stage 0 slice selection.
2. Authenticated Redivis IMU zip and Databrary Vol. 1882 video/transcript
   staging into owner-private scratch storage.
3. Video/audio/GPMF stream probing and IMU-to-video timing checks.
4. Non-wrapping linear lag signal analysis (-5s to +5s) and the
   "mom's talking face" audit.
"""
