# Can adult articular cartilage support longitudinal bone growth after epiphyseal fusion?

**Syed Abdullah Imam**  
Independent researcher  
17 December 2026 · Version 1 · Hypothesis preprint

[Read the paper](adult-articular-cartilage-and-longitudinal-bone-growth.pdf)

This preprint has not undergone peer review. It reports a mathematical model and a proposed biological test. No experiment in people or tissue was conducted for this paper. It provides no evidence that any treatment increases adult height.

## Abstract

Could an adult joint add bone along its long axis while keeping its cartilage intact? A model tracks the joint surface and the two boundaries between cartilage, calcified cartilage and bone. In the model, the same cartilage thickness measurements are compatible with different amounts of permanent bone gain. Distinguishing those outcomes requires tracking the bone boundary and the joint surface relative to the shaft. The prediction is that retention of new cartilage matrix would precede lasting movement of both boundaries at the same location. The biological step connecting those events remains unverified.

## Reproducing the calculation

At scaled time one, excess cartilage depth is 0.552 in each scenario. The limiting surface shifts are 0, 0.316 and 0.632 in dimensionless units. These are model outputs. They cannot be converted into centimeters of adult height.

[Figure code and numerical check](source/figures.py)

Run `python figures.py` from the source folder in a writable directory. The script plots both figures, compares the analytic solution with numerical integration on either side of the input change and prints the largest absolute difference. It requires no patient data. The release check used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8 with Liberation Serif. The maximum absolute difference was below 0.000000000001 on the evaluation grid. This checks the equations only.

## Contributions

Syed Abdullah Imam set the question and scope, reviewed the paper and accepts responsibility for its contents. OpenAI ChatGPT developed the hypothesis and model, assisted with the literature review, drafted the text and wrote the Python code used to generate the figures and verify the calculations.
