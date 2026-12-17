# Poker Hands as Neural Activation Functions

Syed Abdullah Imam, Independent Researcher

Research preprint, version 1.1, 17 December 2026. This version has not been peer reviewed.

[Read the paper](poker-hands-as-neural-activation-functions.pdf) · [Standalone Python activation](activation.py)

## Abstract

The input of a neuron changes the odds of red cards in a five card hand. Its output is the expected score of the hand. For ordered categories, the response has just one shape parameter after location and scale are removed. The paper derives the attainable range, constructs a rule for detecting any bounded interval of positive input magnitudes and shows why a simple quadratic makes the same threshold decisions. Tests on digits and Wine find no consistent accuracy advantage over standard activation functions. Output normalization materially changes training outcomes.

## Reproduction

Download the PDF and open its attachments panel in a desktop PDF reader to save PokerSource.zip. The archive contains the LaTeX manuscript, figures, all six run files, the complete training code, and verification scripts. The GitHub preview does not show PDF attachments.

With Poppler installed, the same archive can be extracted from the downloaded PDF in a terminal.

```sh
pdfdetach -save 1 -o PokerSource.zip poker-hands-as-neural-activation-functions.pdf
unzip PokerSource.zip
```

Compile main.tex twice with pdfLaTeX from the source directory. Use experiments/README.md to regenerate the figures or repeat all 3,080 fits. Data attribution and the evaluation protocol are included.

## Contributions

The author proposed the use of poker hands as neural activation functions, reviewed the work and takes responsibility for it. ChatGPT developed the probability model and proofs, implemented and ran the experiments, generated the figures and drafted and revised the paper.
