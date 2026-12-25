# Results revision

Seven exported prediction sets checked against the supplied manifest; accuracy, macro-F1 and confusion matrices recomputed. No checkpoint inference or retraining. Latest text-only run used provisionally. A2 original benchmark and exported timings are distinct. Dataset license, original image equivalence, A2 approval, final contributions and official rubric remain unverified.

Text-only minus Image-only: -2.35 percentage points, 95\% paired stratified bootstrap interval [-5.19, 0.47], exact McNemar $p=0.2085$ (116 versus 137 uniquely correct).
Concat minus Image-only: 7.46 percentage points, 95\% paired stratified bootstrap interval [5.32, 9.71], exact McNemar $p=1.299e-11$ (121 versus 37 uniquely correct).
Gated minus Image-only: 6.43 percentage points, 95\% paired stratified bootstrap interval [4.11, 8.78], exact McNemar $p=1.152e-07$ (122 versus 52 uniquely correct).
Gated minus Concat: -1.03 percentage points, 95\% paired stratified bootstrap interval [-2.63, 0.56], exact McNemar $p=0.1354$ (31 versus 45 uniquely correct).
