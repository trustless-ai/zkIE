# Attention-sink background (not checkpoint validation)

Read [Ran-Milo, Ofek and Mendel, *A Mechanistic Account of Attention Sinks in GPT-2*, arXiv:2604.14722v1, Appendix A.2](https://arxiv.org/html/2604.14722v1#A2) and Sections 2.2.1, 3.1, 3.2.6.

The paper identifies coordinates 138, 378 and 447 as extreme components of the first-position effective positional encoding in its studied model. Its explanation concerns the first-layer MLP processing positional information, followed by interaction with query bias and key projection. It is not an identification of those coordinates with token identity. The reported effective positional encoding is a proxy for the net positional contribution, not an exact decomposition of the full nonlinear model.

This is background supporting a research question. It does not establish the behavior of zkIE's pinned checkpoint, integer arithmetic, or these nine fixtures. Our saved tensor measurements and source pins remain the evidence for this experiment; the previous research conclusions are unchanged.
