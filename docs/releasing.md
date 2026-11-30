# Releasing CoordinationZ

Update the version in `meson.build` and `source/coordinationz/__init__.py` together. From a committed checkout, install `build` and `twine`, then run:

```bash
python -m build
python -m twine check --strict dist/*
```

Use a clean environment to install the built wheel and run `python -m pytest -q` and `python reproduction/check_null_model.py --exact-only`. CI also installs from the source distribution and tests the repaired wheels on each supported platform.

After CI passes on the release commit, push the matching `vX.Y.Z` tag to `osome-iu/coordinationz`. The release job validates the tag against the built files and sends the tested artifacts to PyPI using OpenID Connect. The `coordinationz` PyPI project must trust owner `osome-iu`, repository `coordinationz`, and workflow `build-publish-pypi.yml`, with the environment field empty. Check this setting after a repository transfer. [PyPI publisher settings](https://pypi.org/manage/project/coordinationz/settings/publishing/)

Verify the new version from a clean virtual environment after the workflow finishes:

```bash
python -m pip install --no-cache-dir coordinationz==X.Y.Z
python -c "from coordinationz import __version__, fastcosine; print(__version__, fastcosine.nullModelPValuesStreaming.__name__)"
```
