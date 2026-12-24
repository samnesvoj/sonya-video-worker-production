"""The API-side tests under integration/site_patch/*/api import the production API package (scripts.midroll_routes,
scripts.more_clips_routes, scripts.presets_routes …) that exists only on the site server, not in this worker repo.
They are run there (see each patch's README); collecting them here fails with ImportError and turned `ci` red."""
collect_ignore_glob = ["*/api/test_*.py"]
