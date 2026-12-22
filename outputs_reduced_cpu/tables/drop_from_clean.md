| Model                     | Preprocessing        |   gradient_mild |   gradient_strong |   shadow_mild |   shadow_strong |   glare_mild |   glare_strong |
|:--------------------------|:---------------------|----------------:|------------------:|--------------:|----------------:|-------------:|---------------:|
| Custom CNN (from scratch) | P0: No preprocessing |           0.017 |             0.107 |         0.029 |           0.263 |        0.011 |          0.157 |
| Custom CNN (from scratch) | P1: CLAHE            |           0.010 |             0.039 |         0.013 |           0.166 |        0.000 |          0.045 |
| Custom CNN (from scratch) | P2: Retinex (MSR)    |          -0.005 |             0.016 |         0.004 |           0.223 |        0.009 |          0.217 |
| ResNet-18 (random init)   | P0: No preprocessing |           0.013 |             0.143 |         0.006 |           0.524 |        0.119 |          0.506 |