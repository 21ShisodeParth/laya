Diagnostic PyTorch Profiler traces from one saved document per benchmark workload.
Each trace records one profiled call after one warm-up.
The 16 Chrome trace JSON files are stored inside profiler_capture_repeat5.zip; the index records each ZIP member.
Extract the archive in this directory, then open the extracted traces in https://ui.perfetto.dev/ using Open trace file.
Profiler overhead affects timings. Do not treat these as benchmark latency estimates or add them to score tables.
