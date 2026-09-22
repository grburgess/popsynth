# Static version, replacing versioneer (which relied on pkg_resources /
# git-tag introspection and broke editable installs under uv on
# Python 3.12). See py312-numpy2 branch.

__version__ = "1.1.1+py312"


def get_versions():
    return {"version": __version__}
