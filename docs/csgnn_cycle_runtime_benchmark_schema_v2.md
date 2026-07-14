# CSGNN cycle runtime benchmark schema V2

The future CUDA benchmark uses ZINC train indices 0 through 255 only, with the four main variants, batch size 128, hidden dimension 64, four layers, K=4, and R=6. It performs 10 warmups and 30 measured forward plus 30 measured forward-backward iterations using CUDA events and synchronization only at measurement boundaries.

The report records nearest-rank p95 and median latency, peak GPU memory, and the runtime-backend identity. It reads no targets and computes no MAE, optimizer step, checkpoint, training result, validation, or test access.

The required future CSGNN-C gate is forward-backward median and p95 no greater than 3x Base. The recommended Full reporting threshold is 4x Base. This phase does not authorize or execute the CUDA benchmark.
