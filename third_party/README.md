# Upstream model and Digital RF sources

Run `bash scripts/fetch_upstream_sources.sh` **on a machine with GitHub access** to fetch upstream code
in this directory. The downloader, preprocessing, evaluation, integration wrappers, and original
PyTorch convolutional autoencoder in `src/` are shipped in this repository.

Fetched checkouts are ignored by Git. [sources.json](sources.json) records the upstream revisions for
source inspection. Runtime integrations use published Python distributions from the project lock,
and the native neural models live in `src/`.
Original repos retain their original license obligations; HamSCI/DRF_processing is GPL-3.0.
Review those licenses before copying or redistributing any upstream code.
