# Release notes

The frozen result workbooks and compact retained models are included. Bootstrap checkpoint CSV files are generated during Stage 8 and are intentionally omitted from the release because they are resumable intermediates. Stage 8 writes them under the corresponding `Selection_stability/checkpoints/` directory.

Stage 4 may also write a transient `full_development.joblib` while fitting candidate models. The selected model and downstream frozen models required by later stages are included.
