# Attribution and Prior Art

`indextune` combines classic information retrieval, dimensionality reduction, and approximate nearest-neighbor algorithms into a deterministic held-out hyperparameter tuner:

1. **Feature Hashing (`HashingEmbedder`)**: Kilian Weinberger, Anirban Dasgupta, John Langford, Alex Smola, and Josh Attenberg, *"Feature Hashing for Large Scale Multitask Learning"*, ICML 2009, pp. 1113-1120.
2. **Latent Semantic Analysis / Truncated SVD (`SVDReducer`)**: Scott Deerwester, Susan T. Dumais, George W. Furnas, Thomas K. Landauer, and Richard Harshman, *"Indexing by Latent Semantic Analysis"*, JASIS, Vol. 41, No. 6 (1990), pp. 391-407.
3. **Random Projection (`RandomProjection`)**: William B. Johnson and Joram Lindenstrauss, *"Extensions of Lipschitz mappings into a Hilbert space"*, Contemporary Mathematics, Vol. 26 (1984), pp. 189-206.
4. **Random-Hyperplane LSH (`LSHIndex`)**: Moses S. Charikar, *"Similarity Estimation Techniques from Rounding Algorithms"*, STOC 2002, pp. 380-388.
5. **Random-Search Control Baselines**: James Bergstra and Yoshua Bengio, *"Random Search for Hyper-Parameter Optimization"*, JMLR, Vol. 13 (2012), pp. 281-305.

## Related Open-Core & Hosted Ecosystem

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator) (MIT): Multi-Silo Org Brain generator with continuous `0-100%` analog confidence calibration (`70%` Default Usable Confidence) and MCP server.
- [in-memory-vector-index](https://github.com/Amarel-Taylor-Scott/in-memory-vector-index) (MIT): Zero-dependency Python vector index.
- [0-100 Analog Confidence & Contention Grader](https://teleionlabs.com/grader) and [Hosted Plans](https://teleionlabs.com/pricing): Continuous `0-100%` confidence/contention evaluation and hosted remote MCP Org Brain.

No external library code is vendored in this repository. All source code is MIT-licensed.
